import argparse

import torch

from dataloader import extract_features
from model import Segmentor


def to_bool(value):
    if isinstance(value, str):
        return value.lower() in ['true', '1', 'yes', 'y']
    return bool(value)


def parse_args():
    parser = argparse.ArgumentParser(description='inference on a single wav file')
    parser.add_argument('--wav_path', type=str, required=True, help='path to a single wav file')
    parser.add_argument('--ckpt_path', type=str, required=True, help='path to a model checkpoint')
    parser.add_argument('--dataset', type=str, default='timit', choices=['timit', 'buckeye'])
    parser.add_argument('--feats', type=str, default='mfcc', choices=['mfcc', 'mel'])
    parser.add_argument('--n_fft', type=int, default=160)
    parser.add_argument('--hop_length', type=int, default=160)
    parser.add_argument('--n_mels', type=int, default=40)
    parser.add_argument('--n_mfcc', type=int, default=13)
    parser.add_argument('--delta_feats', default=False, action='store_true')
    parser.add_argument('--dist_feats', default=False, action='store_true')
    parser.add_argument('--normalize', default=False, action='store_true')
    parser.add_argument('--rnn_hidden_size', type=int, default=200)
    parser.add_argument('--rnn_layers', type=int, default=2)
    parser.add_argument('--rnn_dropout', type=float, default=0.3)
    parser.add_argument('--birnn', type=to_bool, default=True)
    parser.add_argument('--min_seg_size', type=int, default=1)
    parser.add_argument('--max_seg_size', type=int, default=100)
    parser.add_argument('--max_len', type=int, default=500)
    parser.add_argument('--n_classes', type=int, default=39)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    args.cuda = args.device.startswith('cuda')
    args.rnn_input_size = {'mfcc': args.n_mfcc * (3 if args.delta_feats else 1) + (4 if args.dist_feats else 0),
                           'mel': args.n_mels}[args.feats]
    if args.dataset == 'buckeye' and args.n_classes == 39:
        args.n_classes = 40
    return args


def load_model(args):
    device = torch.device(args.device)
    model = Segmentor(args).to(device)
    ckpt = torch.load(args.ckpt_path, map_location=args.device)
    state = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
    model_state = model.state_dict()
    weights = {k.replace('segmentor.', ''): v for k, v in state.items()}
    weights = {k: v for k, v in weights.items() if k in model_state and model_state[k].shape == weights[k].shape}
    model_state.update(weights)
    model.load_state_dict(model_state)
    model.eval()
    return model, device


def main():
    args = parse_args()
    model, device = load_model(args)

    spect = extract_features(args.wav_path, args)
    if spect.size(0) > args.max_len:
        spect = spect[:args.max_len]

    length = torch.LongTensor([spect.size(0)]).to(device)
    x = spect.unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(x, length)

    pred_seg = out['pred'][0]
    print('predicted boundary frames:', pred_seg)
    print('predicted boundary samples:', [int(b * args.hop_length) for b in pred_seg])


if __name__ == '__main__':
    main()
