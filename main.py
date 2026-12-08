import torch
import tiktoken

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
