"""
Launch script for Distributed Data Parallel training.
Supports single-node multi-GPU and multi-node training.

Usage:
    # Single GPU
    python scripts/launch_ddp.py --gpus 1

    # Multi-GPU (single node)
    python scripts/launch_ddp.py --gpus 4

    # Multi-node (requires separate launch on each node)
    python scripts/launch_ddp.py --gpus 4 --nnodes 2 --node_rank 0 --master_addr 192.168.1.1
"""

import argparse
import os
import sys
import subprocess

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def setup_distributed(rank, world_size, master_addr, master_port):
    """Initialize distributed process group."""
    os.environ['MASTER_ADDR'] = master_addr
    os.environ['MASTER_PORT'] = str(master_port)
    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    os.environ['LOCAL_RANK'] = str(rank)

    # Initialize process group
    dist.init_process_group(
        backend='nccl' if torch.cuda.is_available() else 'gloo',
        init_method=f'tcp://{master_addr}:{master_port}',
        world_size=world_size,
        rank=rank
    )

    if torch.cuda.is_available():
        torch.cuda.set_device(rank)


def cleanup():
    """Cleanup distributed resources."""
    if dist.is_initialized():
        dist.destroy_process_group()


def worker_fn(rank, world_size, args):
    """Worker function for each process."""
    setup_distributed(rank, world_size, args.master_addr, args.master_port)

    print(f"Worker {rank}/{world_size} initialized on device {torch.cuda.current_device() if torch.cuda.is_available() else 'cpu'}")

    # Import and run training
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

    from distributed.ddp_trainer import DDPTrainer
    from models.architectures import create_model

    # Create model
    model = create_model(
        model_type=args.model_type,
        input_dim=args.input_dim,
        hidden_dim=args.hidden_dim,
        output_dim=args.output_dim,
        dropout=args.dropout
    )

    # Initialize trainer
    trainer = DDPTrainer(
        model=model,
        local_rank=rank,
        world_size=world_size,
        backend='nccl' if torch.cuda.is_available() else 'gloo'
    )

    print(f"Worker {rank}: Trainer initialized")

    # In a real scenario, you would load data and train here
    # For demo, just print info
    print(f"Worker {rank}: Model has {model.get_num_parameters():,} parameters")

    cleanup()


def main():
    parser = argparse.ArgumentParser(description='Launch DDP Training')

    # Distributed settings
    parser.add_argument('--gpus', type=int, default=1, help='Number of GPUs per node')
    parser.add_argument('--nnodes', type=int, default=1, help='Number of nodes')
    parser.add_argument('--node_rank', type=int, default=0, help='Rank of this node')
    parser.add_argument('--master_addr', type=str, default='localhost', help='Master address')
    parser.add_argument('--master_port', type=int, default=29500, help='Master port')

    # Model settings
    parser.add_argument('--model_type', type=str, default='deep', choices=['simple', 'deep', 'conv'])
    parser.add_argument('--input_dim', type=int, default=784)
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--output_dim', type=int, default=10)
    parser.add_argument('--dropout', type=float, default=0.1)

    args = parser.parse_args()

    # Calculate world size
    world_size = args.gpus * args.nnodes

    print(f"Launching DDP training with {world_size} processes")
    print(f"  GPUs per node: {args.gpus}")
    print(f"  Nodes: {args.nnodes}")
    print(f"  Master: {args.master_addr}:{args.master_port}")

    if args.gpus > 1:
        # Multi-GPU: spawn processes
        mp.spawn(
            worker_fn,
            args=(world_size, args),
            nprocs=args.gpus,
            join=True
        )
    else:
        # Single GPU: run directly
        worker_fn(args.node_rank, world_size, args)


if __name__ == '__main__':
    main()
