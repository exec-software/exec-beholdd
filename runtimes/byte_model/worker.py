"""CPU execution worker for Beholdd's verified MoEoE byte checkpoints."""

import argparse
import codecs
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

import torch


CONTEXT_BYTES = 512
ARCHITECTURES = {
    'flat_moe': ('flat_moe', dict(d_ff=128, n_exp=8, top_k=2)),
    'moeoe_block_n4_group_weighted': ('moeoe_block_route', dict(
        total_width=256, n_slots=4, n_factors=4, route_mode='grouped', mixture='weighted')),
}


def send(event, **fields):
    print(json.dumps(dict(event=event, **fields), ensure_ascii=True, separators=(',', ':')), flush=True)


def load(args):
    # Read once so the verified bytes and the bytes deserialized are identical.
    payload = args.checkpoint.read_bytes()
    if sha256(payload).hexdigest() != args.sha256:
        raise ValueError('Checkpoint SHA-256 mismatch')
    sys.path.insert(0, str(args.implementation / 'train'))
    from model import LM

    data = torch.load(io.BytesIO(payload), weights_only=True, map_location='cpu')
    arm = data.get('arm')
    if arm not in ARCHITECTURES or (data['kind'], data['cfg']) != ARCHITECTURES[arm]:
        raise ValueError('Unsupported checkpoint architecture or configuration')
    model = LM(256, 256, 4, 4, data['kind'], data['cfg']).eval()
    state = data['state_dict']
    if not all(isinstance(tensor, torch.Tensor) and torch.isfinite(tensor).all().item()
               for tensor in state.values()):
        raise ValueError('Checkpoint has invalid tensors')
    model.load_state_dict(state, strict=True)
    return model, arm


@torch.inference_mode()
def generate(model, prompt, budget):
    ids = list(prompt)
    decoder = codecs.getincrementaldecoder('utf-8')('replace')
    for _ in range(budget):
        logits, _, _ = model(torch.tensor([ids[-CONTEXT_BYTES:]], dtype=torch.long))
        byte = int(logits[0, -1].argmax())
        ids.append(byte)
        send('byte', value=byte, text=decoder.decode(bytes((byte,))))
    send('done', tail=decoder.decode(b'', final=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--implementation', required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model, arm = load(args)
    send('ready', sha256=args.sha256, architecture=arm, context_bytes=CONTEXT_BYTES)
    for line in sys.stdin.buffer:
        request = json.loads(line)
        prompt = bytes(request['prompt'])
        budget = request['max_bytes']
        if not 0 < len(prompt) <= CONTEXT_BYTES or type(budget) is not int or not 0 < budget <= CONTEXT_BYTES:
            raise ValueError('Invalid request bounds')
        generate(model, prompt, budget)


if __name__ == '__main__':
    main()
