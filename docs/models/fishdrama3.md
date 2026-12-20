# Fish Drama 3

Fish Drama 3 is the speech model of this fork: a Qwen3.5-35B-A3B-family backbone with an audio codebook tower and the
Fish DAC codec. Convert a checkpoint with `python tools/convert/convert.py --checkpoint DIR --experts-mxfp8 0-39 --codec-npz CODEC.NPZ --out PACK.basalt`;
see `docs/agents.md` for building and running it.
