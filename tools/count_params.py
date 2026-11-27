"""Count CBMNet-Large parameters by module.

The network options come from --checkpoint when given, then from the command line,
otherwise the original model (all options off). Works on both feature branches
because the options are read from NETWORK_DEFAULTS.

Usage (from the project root):
  python -m tools.count_params
  python -m tools.count_params --synth_head blend --occ_cues --flow_aux
  python -m tools.count_params --checkpoint train/e3_blend_occ_aux/last.pth
"""
import argparse
from collections import defaultdict
from models.model import MyModel
from util.common import NETWORK_DEFAULTS, checkpoint_network_config
from util.checkpoint import read_checkpoint

# Layers of the source checkpoint that the forward pass never uses (dropped by load_weights).
UNUSED_PREFIXES = ('conv_list.', 'flownet.corr_refinement.3.')


def add_network_arguments(parser):
    for key, default in NETWORK_DEFAULTS.items():
        if isinstance(default, bool):
            parser.add_argument('--' + key, action='store_true', default=None)
        else:
            parser.add_argument('--' + key, type=type(default), default=None)


def group_of(name):
    parts = name.split('.')
    if parts[0] == 'flownet':
        if parts[1].startswith('full_res_'):
            return 'flownet.full_res_*        [new]'
        return 'flownet.' + parts[1]
    if parts[0] == 'transformer' and parts[1] == 'aux_inject':
        return 'transformer.aux_inject    [new]'
    if parts[0] == 'heads':
        return 'heads (blend)             [new]'
    return parts[0]


def state_dict_of(checkpoint):
    state = checkpoint
    for key in ('model', 'model_state_dict', 'state_dict'):
        if isinstance(state, dict) and key in state:
            state = state[key]
            break
    clean = {}
    for key, value in state.items():
        while key.startswith('module.'):
            key = key[len('module.'):]
        if hasattr(value, 'numel'):
            clean[key] = value
    return clean


def millions(count):
    return f'{count / 1e6:.3f} M'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', help='read the network options (and stored tensors) from this checkpoint')
    add_network_arguments(parser)
    args = parser.parse_args()

    checkpoint = read_checkpoint(args.checkpoint) if args.checkpoint else None
    config = checkpoint_network_config(checkpoint) if checkpoint is not None else dict(NETWORK_DEFAULTS)
    for key in NETWORK_DEFAULTS:
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    model = MyModel(**config)

    groups = defaultdict(int)
    flow_total = total = 0
    for name, parameter in model.named_parameters():
        count = parameter.numel()
        groups[group_of(name)] += count
        total += count
        if name.startswith('flownet.'):
            flow_total += count

    print(f'Network options: {config}')
    print(f"{'module':<34}{'params':>14}{'share':>9}")
    for name in sorted(groups, key=lambda n: (not n.startswith('flownet'), n)):
        print(f'{name:<34}{groups[name]:>14,}{100 * groups[name] / total:>8.2f}%')
    print('-' * 57)
    print(f"{'FlowNet (stage one)':<34}{flow_total:>14,}  {millions(flow_total)}")
    print(f"{'Synthesis (stage two)':<34}{total - flow_total:>14,}  {millions(total - flow_total)}")
    print(f"{'Total':<34}{total:>14,}  {millions(total)}")

    if checkpoint is not None:
        state = state_dict_of(checkpoint)
        stored = sum(v.numel() for v in state.values())
        unused = sum(v.numel() for k, v in state.items() if k.startswith(UNUSED_PREFIXES))
        print(f'\nCheckpoint tensors: {stored:,} ({millions(stored)}), '
              f'of which never-used source layers: {unused:,} ({millions(unused)})')


if __name__ == '__main__':
    main()
