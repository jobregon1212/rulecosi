"""Split '0-5,9,12-3000' into Slurm array chunks no larger than MaxArraySize.

Prints one 'OFFSET:ARRAY' per chunk; task id + OFFSET = manifest index."""
import sys


def chunks(ranges, max_size):
    idx = []
    for part in filter(None, ranges.split(',')):
        a, _, b = part.partition('-')
        idx.extend(range(int(a), int(b or a) + 1))
    blocks = []
    for i in idx:                       # task ids must stay below max_size
        if not blocks or i - blocks[-1][0] >= max_size:
            blocks.append([])
        blocks[-1].append(i)
    out = []
    for block in blocks:
        off = block[0]
        rel, j = [], 0
        while j < len(block):
            k = j
            while k + 1 < len(block) and block[k + 1] == block[k] + 1:
                k += 1
            rel.append(str(block[j] - off) if j == k else f'{block[j] - off}-{block[k] - off}')
            j = k + 1
        out.append(f'{off}:{",".join(rel)}')
    return out


if __name__ == '__main__':
    print('\n'.join(chunks(sys.argv[1], int(sys.argv[2]))))
