"""Replay a pure-torch function through a captured CUDA graph (fixed shapes, no host syncs inside)."""

import torch


class Graphed:
    def __init__(self, fn, *example_args, warmup=3):
        self.fn = fn
        self.inputs = [a.clone() for a in example_args]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                fn(*self.inputs)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.outputs = fn(*self.inputs)

    def __call__(self, *args):
        for dst, src in zip(self.inputs, args):
            dst.copy_(src)
        self.graph.replay()
        return self.outputs
