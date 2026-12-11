import math

def get_mem(name, shape, sparsity, uint="MB", M=8, vector_length=8):
    m, k = shape
    density = 1 - sparsity
    nnz = m * k * density

    if uint == "KB":
        u = 1024
    elif uint == "MB":
        u = 1024 * 1024
    else:
        u = 1

    if name == "vec":
        num_vector = int(nnz / vector_length)
        row_bytes = ((m / vector_length) + 1) * 4
        col_byte = num_vector * 4
        return row_bytes / u, col_byte / u
    
    elif name == "bv":
        # vector_length = 32
        row = m / vector_length
        col = int((k / 64) * (64 * density))
        pad = math.ceil(float(col) / 8) * 8 - col
        col_byte = col * row
        pad_col_byte = pad * row
        return col_byte / u, pad_col_byte / u
    
    elif name == "vnm":
        # vector_length = 32
        num_vector = int(nnz / vector_length)
        col_byte = int(m / vector_length) * int(k / M) * 4 
        meta = nnz * 2 / 8
        return col_byte / u, meta / u
    
    else:
        raise NotImplementedError