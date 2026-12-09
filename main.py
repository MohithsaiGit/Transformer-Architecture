import torch
import tiktoken
import torch.nn as nn


tokenizer = tiktoken.get_encoding("r50k_base")

sample_ticket =( "Ticket ID: NET-134\n"
                "Priority:Critical\n"
                "Reported By:Multiple Users\n"
                "Issue: Around 10 users lost connectivity\n"
               "RESOLUTION: Disconnect the unauthorized desktop switch from wall port\n"   
             )

token_ids = tokenizer.encode(sample_ticket)
print(f"character count: {len(sample_ticket)}")
print(f"Token count: {len(token_ids)}")
print(f"First 10 tokens:{[tokenizer.decode([t]) for t in token_ids[:10]]}")

class TicketDataset:
    def __init__(self,text: str, block_size: int):
        self.block_size = block_size
        self.data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    def get_batch (self, batch_size: int, device: str):
        max_start = len(self.data)- self.block_size -1
        starts = torch.randint(0, max_start, (batch_size,))

        x = torch.stack([self.data[i : i + self.block_size] for i in starts])
        y = torch.stack([self.data[i +1 : i + self.block_size + 1] for i in starts])
        return x.to(devices), y.to(device)

class inputembedding(nn.Module):
    def __init__(self,input_size:int, n_embd:int,block_size: int, dropout:float):
        self.token_embd = nn.Embedding(input_size,n_embd)
        self.pos_embd = nn.Embedding(block_size,n_embd)
        self.drop = nn.Dropout(dropout)
        self.block_size = block_size

    def forward(self, idx: torch.Tensor)-> torch.Tensor:
        B,T = idx.shape

        if T > self.block_size:
            raise ValueError("Sequence exceeds block_size")

        positions = torch.arrange(T,device = idx.device)
        tok_vecs =self.token_embd(idx)
        pos_vecs = self.pos_embd(positions)

        x = tok_vecs + pos_vecs
        return self.drop(x)


