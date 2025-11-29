import torch
import torch.nn.functional as F
import math


class IdentityCompressor:
    @staticmethod
    def pack(input: torch.Tensor):
        return (input,)
    
    @staticmethod
    def unpack(input: torch.Tensor, device, dtype):
        return input.to(device=device, dtype=dtype)
    

class CPUCompressor():
    @staticmethod
    def pack(x):
        # return (x,)
        return (x.detach().cpu(),)
    
    @staticmethod
    def unpack(x, device, dtype):
        return x.to(device=device, dtype=dtype)
    

class Config:
    kmean_group_size = 256
config = Config()

class GroupCompressor():
    @staticmethod
    def pack(input, q_bit=4, tail=False):
        orig_shape = input.shape
        if config.kmean_group_size is not None:
            candidate = int(q_bit * config.kmean_group_size)
            group_size = candidate if candidate < input.numel() else input.numel()
        else:
            group_size = input.numel()

        mean_group_n = int(2 ** q_bit)
        mean_group_size = int(group_size // mean_group_n)

        # not quantize if the group size is too small
        # happens when input is a tiny tensor or the config.group_size is allocated too small
        if group_size < mean_group_n:
            assert group_size == input.numel()
            q_labels = torch.arange(group_size, device=input.device, dtype=torch.int8).unsqueeze(0)
            q_means = torch.concat((input, \
                torch.zeros(mean_group_n - group_size, device=input.device, dtype=input.dtype)), dim=-1).unsqueeze(0)
            return q_labels, q_means, torch.tensor(orig_shape)

        flat_input = input.reshape(-1)
        total_numel = flat_input.numel()
        full_groups, left = divmod(total_numel, group_size)
        total_groups = full_groups + (1 if left else 0)

        q_labels = torch.empty((total_groups, group_size), device=input.device, dtype=torch.int8)
        q_means = torch.empty((total_groups, mean_group_n), device=input.device, dtype=input.dtype)

        if full_groups:
            body = flat_input[:full_groups * group_size].view(full_groups, group_size)
            body_sort = body.sort(dim=-1).values
            q_means[:full_groups, 0] = body_sort[:, :mean_group_size].mean(dim=-1)
            q_labels[:full_groups].zero_()
            for i in range(1, mean_group_n):
                start = i * mean_group_size
                end = group_size if i == mean_group_n - 1 else (i + 1) * mean_group_size
                q_means[:full_groups, i] = body_sort[:, start:end].mean(dim=-1)
                q_labels[:full_groups] += (body >= body_sort[:, start:start+1])

        if left:
            tail_vec = flat_input[-left:]
            tail_row = q_labels[-1]
            tail_means = q_means[-1]
            tail_row.zero_()
            tail_mean_group_size = int(left // mean_group_n)

            if left < mean_group_n:
                tail_row[:left] = torch.arange(left, device=input.device, dtype=torch.int8)
                tail_means.zero_()
                tail_means[:left] = tail_vec
            else:
                tail_vec = tail_vec.view(1, left)
                tail_sort = tail_vec.sort(dim=-1).values
                tail_means[0] = tail_sort[:, :tail_mean_group_size].mean()
                tail_row_view = tail_row[:left].view(1, left)
                for i in range(1, mean_group_n):
                    start = i * tail_mean_group_size
                    end = left if i == mean_group_n - 1 else (i + 1) * tail_mean_group_size
                    tail_means[i] = tail_sort[:, start:end].mean()
                    tail_row_view += (tail_vec >= tail_sort[:, start:start+1])

        return q_labels.to(torch.int8), q_means, torch.tensor(orig_shape)

    @staticmethod
    def unpack(q_labels, q_means, orig_shape, device, dtype):
        m, n = q_labels.shape

        if q_means.device != device or q_means.dtype != dtype:
            q_means = q_means.to(device=device, dtype=dtype)
        labels = q_labels.to(device=device, dtype=torch.long)
        input_hat = torch.gather(q_means, 1, labels)
        input_hat = input_hat.view(-1)[:math.prod(orig_shape)].view(*orig_shape)
        return input_hat
    
def rowwise_kmeans(x: torch.Tensor,
                   group_size: int,
                   num_iters: int = 2):
    """
    x:           (m, n) tensor
    group_size:  number of clusters per row (gs)
    num_iters:   k-means iterations

    Returns:
        labels: (m, n)   long tensor of cluster assignments
        means:  (m, gs)  cluster centers per row
    """
    assert x.dim() == 2, "x must be (m, n)"
    m, n = x.shape
    assert 1 <= group_size <= n, "group_size must be in [1, n]"

    device = x.device
    dtype = x.dtype

    init_idx = torch.randint(low=0, high=n, size=(m, group_size), device=device)
    centers = x.gather(dim=1, index=init_idx)

    for _ in range(num_iters):
        x_expanded = x.unsqueeze(-1)
        centers_expanded = centers.unsqueeze(1)
        dists = (x_expanded - centers_expanded) ** 2
        labels = dists.argmin(dim=-1)

        one_hot = F.one_hot(labels, num_classes=group_size).to(dtype)
        sums = (x.unsqueeze(-1) * one_hot).sum(dim=1)
        counts = one_hot.sum(dim=1)
        new_centers = sums / counts.clamp_min(1.0)

        valid = counts > 0
        centers = torch.where(valid, new_centers, centers)

    return labels, centers


class KMeansCompressor:
    @staticmethod
    def pack(input: torch.Tensor, q_bit: int = 4, num_iters: int = 5):
        orig_shape = input.shape
        num_clusters = 2 ** q_bit

        if config.kmean_group_size is not None:
            candidate = int(q_bit * config.kmean_group_size)
            group_size = candidate if candidate < input.numel() else input.numel()
        else:
            group_size = input.numel()

        if group_size < num_clusters:
            # fall back to identity if too few elements for kmeans
            q_labels = torch.arange(group_size, device=input.device, dtype=torch.int8).unsqueeze(0)
            q_means = torch.concat((input, torch.zeros(num_clusters - group_size, device=input.device, dtype=input.dtype)), dim=-1).unsqueeze(0)
            return q_labels, q_means, torch.tensor(orig_shape)

        flat = input.reshape(-1)
        total_numel = flat.numel()
        full_groups, left = divmod(total_numel, group_size)
        total_groups = full_groups + (1 if left else 0)

        q_labels = torch.empty((total_groups, group_size), device=input.device, dtype=torch.int8)
        q_means = torch.empty((total_groups, num_clusters), device=input.device, dtype=input.dtype)

        if full_groups:
            body = flat[:full_groups * group_size].view(full_groups, group_size)
            labels_body, means_body = rowwise_kmeans(body, num_clusters, num_iters=num_iters)
            q_labels[:full_groups] = labels_body.to(torch.int8)
            q_means[:full_groups] = means_body

        if left:
            tail_vec = flat[-left:].view(1, left)
            tail_row = q_labels[-1]
            tail_means = q_means[-1]
            tail_row.zero_()

            if left < num_clusters:
                # not enough points for kmeans; copy values and pad centers
                tail_row[:left] = torch.arange(left, device=input.device, dtype=torch.int8)
                tail_means.zero_()
                tail_means[:left] = tail_vec
            else:
                labels_tail, means_tail = rowwise_kmeans(tail_vec, num_clusters, num_iters=num_iters)
                tail_row[:left] = labels_tail.to(torch.int8)
                tail_means[:] = means_tail

        return q_labels, q_means, torch.tensor(orig_shape)

    @staticmethod
    def unpack(q_labels: torch.Tensor, q_means: torch.Tensor, orig_shape: torch.Tensor, device, dtype):
        if q_means.device != device or q_means.dtype != dtype:
            q_means = q_means.to(device=device, dtype=dtype)
        labels = q_labels.to(device=device, dtype=torch.long)
        input_hat = torch.gather(q_means, 1, labels)
        input_hat = input_hat.view(-1)[:math.prod(orig_shape)].view(*orig_shape)
        return input_hat
    

class DropCompressor:
    @staticmethod
    def pack(input: torch.Tensor, ratio: int = 2):
        """
        Keep the top n/ratio columns by mean (over the penultimate dimension).

        Args:
            input: (..., m, n) tensor.
            ratio: compression ratio; larger ratio keeps fewer columns.

        Returns:
            kept:   (..., m, k) tensor with selected columns.
            idx:    (..., k) indices of kept columns.
            shape:  original shape tensor for restoration.
        """
        orig_shape = input.shape
        m, n = orig_shape[-2], orig_shape[-1]
        k = max(1, n // ratio)

        # column means to decide which columns to keep
        col_mean = input.mean(dim=-2)
        topk = torch.topk(col_mean, k, dim=-1)
        idx = topk.indices  # (..., k)

        # gather selected columns
        gather_idx = idx.unsqueeze(-2).expand(*orig_shape[:-2], m, k)
        kept = torch.gather(input, dim=-1, index=gather_idx)

        return kept, idx.to(torch.int32), torch.tensor(orig_shape)

    @staticmethod
    def unpack(kept: torch.Tensor, idx: torch.Tensor, orig_shape: torch.Tensor, device, dtype):
        """
        Restore the tensor by scattering kept columns back and filling the rest with zeros.
        """
        target_shape = tuple(orig_shape.tolist())
        m, n = target_shape[-2], target_shape[-1]

        output = torch.zeros(target_shape, device=device, dtype=dtype)
        scatter_idx = idx.to(device=device, dtype=torch.long).unsqueeze(-2).expand(*target_shape[:-2], m, idx.shape[-1])
        output.scatter_(-1, scatter_idx, kept.to(device=device, dtype=dtype))
        return output

if __name__ == "__main__":
    torch.manual_seed(0)

    x = torch.randn(3, 100, 128).cuda()
    q_labels, q_means, orig_shape = GroupCompressor.pack(x)
    x_hat = GroupCompressor.unpack(q_labels, q_means, orig_shape, device=x.device, dtype=x.dtype)

    # trim any padded values introduced during packing
    # x_hat = x_hat.view(-1)[:x.numel()].view_as(x)
    loss = (x - x_hat).square().mean()
    print(f"GroupCompressor squared loss: {loss.item():.6f}")
    pass
