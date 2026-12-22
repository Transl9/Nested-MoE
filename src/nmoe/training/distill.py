"""Chunked full-vocabulary forward KL with optional vocabulary parallelism."""

import torch
import torch.distributed as dist


def _reduce(tensor, op, group, world):
    if world > 1:
        dist.all_reduce(tensor, op=op, group=group)
    return tensor


def _log_probs(logits, temperature, group, world, valid_columns=None):
    z = logits.float() / temperature
    if valid_columns is not None:
        z = z.masked_fill(~valid_columns, float("-inf"))
    maximum = _reduce(z.max(-1, keepdim=True).values, dist.ReduceOp.MAX, group, world)
    centered = z - maximum
    norm = _reduce(centered.exp().sum(-1, keepdim=True), dist.ReduceOp.SUM, group, world)
    return centered - norm.log()


class FullVocabularyForwardKL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, student, teacher, labels, temperature, vocab_size, group, chunk_size):
        assert student.shape == teacher.shape and student.shape[:-1] == labels.shape
        assert labels.dtype == torch.int64 and temperature > 0 and chunk_size > 0
        world = dist.get_world_size(group) if group is not None else 1
        rank = dist.get_rank(group) if group is not None else 0
        width = student.shape[-1]
        assert 0 < vocab_size <= world * width
        assert bool(((labels == -100) | ((labels >= 0) & (labels < vocab_size))).all())
        s, t = student.reshape(-1, width), teacher.reshape(-1, width)
        ys = labels.reshape(-1)
        columns = torch.arange(rank * width, (rank + 1) * width, device=s.device) < vocab_size
        loss = torch.zeros(len(ys), dtype=torch.float32, device=s.device)
        for begin in range(0, len(ys), chunk_size):
            end = min(begin + chunk_size, len(ys))
            log_s = _log_probs(s[begin:end], temperature, group, world, columns)
            log_t = _log_probs(t[begin:end].to(s.device), temperature, group, world, columns)
            difference = (log_t - log_s).masked_fill(~columns, 0.0)
            value = _reduce((log_t.exp() * difference).sum(-1), dist.ReduceOp.SUM, group, world)
            loss[begin:end] = (value * temperature**2).masked_fill(ys[begin:end] == -100, 0.0)
        ctx.save_for_backward(student, teacher, labels)
        ctx.temperature, ctx.vocab_size, ctx.group = temperature, vocab_size, group
        ctx.world, ctx.rank, ctx.chunk_size = world, rank, chunk_size
        return loss.reshape_as(labels)

    @staticmethod
    def backward(ctx, grad_output):
        student, teacher, labels = ctx.saved_tensors
        width = student.shape[-1]
        s, t = student.reshape(-1, width), teacher.reshape(-1, width)
        ys = labels.reshape(-1)
        columns = (
            torch.arange(ctx.rank * width, (ctx.rank + 1) * width, device=s.device)
            < ctx.vocab_size
        )
        grad = torch.empty_like(s)
        scale = grad_output.reshape(-1).float()
        for begin in range(0, len(ys), ctx.chunk_size):
            end = min(begin + ctx.chunk_size, len(ys))
            ps = _log_probs(s[begin:end], ctx.temperature, ctx.group, ctx.world, columns).exp()
            pt = _log_probs(
                t[begin:end].to(s.device), ctx.temperature, ctx.group, ctx.world, columns
            ).exp()
            value = (ps - pt) * (ctx.temperature * scale[begin:end, None])
            grad[begin:end] = value.masked_fill((ys[begin:end] == -100)[:, None], 0.0).to(
                s.dtype
            )
        return grad.reshape_as(student), None, None, None, None, None, None


def full_fkl(
    student, teacher, labels, temperature=1.0, vocab_size=None, group=None, chunk_size=256
):
    """Per response-token loss at aligned prediction positions. Mask prompts with -100."""
    if group is not None and vocab_size is None:
        raise ValueError("Specify the real, unpadded vocabulary size for distributed training.")
    return FullVocabularyForwardKL.apply(
        student,
        teacher,
        labels,
        float(temperature),
        student.shape[-1] if vocab_size is None else int(vocab_size),
        group,
        int(chunk_size),
    )
