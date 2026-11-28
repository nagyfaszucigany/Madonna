import os

OUTPUT_FILE = "polynomial_argon.txt"
BATCH_SIZE = 30_000_000
START_DEGREE = 100
POINT_A = (0, 0)
POINT_B = (1, 0)
C1_VALUES = (1, -1, 1j, -1j)
C0_VALUES = (0, 1, 1j)
PER_U = len(C1_VALUES) * len(C0_VALUES)
CHUNK_LIMIT = 10_000


def eval_poly(terms, point):
    x, y = point
    total = 0j
    for coeff, ex, ey in terms:
        total += coeff * (x ** ex) * (y ** ey)
    return total


def format_monomial(u, v):
    parts = []
    if u == 1:
        parts.append("x")
    elif u > 1:
        parts.append(f"x^{u}")
    if v == 1:
        parts.append("y")
    elif v > 1:
        parts.append(f"y^{v}")
    return "*".join(parts)


def format_poly(d, u, v, c1, c0):
    mon = format_monomial(u, v)
    if c1 == 1:
        mid = f" + {mon}"
    elif c1 == -1:
        mid = f" - {mon}"
    elif c1 == 1j:
        mid = f" + i*{mon}"
    else:
        mid = f" - i*{mon}"
    if c0 == 0:
        tail = ""
    elif c0 == 1:
        tail = " + 1"
    else:
        tail = " + i"
    return f"x^{d} - x{mid}{tail}"


def format_const(c0):
    if c0 == 0:
        return "0"
    if c0 == 1:
        return "1"
    return "i"


def build_degree_tables(d):
    if POINT_A == POINT_B:
        raise ValueError("Distinct witness points are required.")
    polys = []
    for u in range(d):
        v = d - u
        for c1 in C1_VALUES:
            for c0 in C0_VALUES:
                terms = [(1, d, 0), (-1, 1, 0), (c1, u, v)]
                if c0 != 0:
                    terms.append((c0, 0, 0))
                deg = max(ex + ey for coeff, ex, ey in terms if coeff != 0)
                if deg != d:
                    raise ValueError("Polynomial degree mismatch.")
                val_a = eval_poly(terms, POINT_A)
                val_b = eval_poly(terms, POINT_B)
                if val_a != val_b:
                    raise ValueError("Witness condition F(a) = F(b) violated.")
                polys.append((format_poly(d, u, v, c1, c0), format_const(c0)))
    p_prefixes = [f"P(x,y) = {p_str} | Q(x,y) = " for p_str, _ in polys]
    p_vals = [val_str for _, val_str in polys]
    const_labels = tuple(format_const(c0) for c0 in C0_VALUES)
    q_suffixes_by_pval = {
        pv: [
            f"{q_str} | a = {POINT_A}, b = {POINT_B}, F(a) = F(b) = ({pv}, {qv})\n"
            for q_str, qv in polys
        ]
        for pv in const_labels
    }
    return p_prefixes, p_vals, q_suffixes_by_pval, len(polys)


def locate_position(index, start_degree):
    d = start_degree
    remaining = index
    while True:
        n_d = PER_U * d
        pairs_d = n_d * n_d
        if remaining < pairs_d:
            return d, remaining
        remaining -= pairs_d
        d += 1


def sanitize_and_count_lines(filepath):
    if not os.path.exists(filepath):
        return 0
    size = os.path.getsize(filepath)
    if size == 0:
        return 0
    with open(filepath, "rb+") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) != b"\n":
            pos = size
            chunk_size = 65536
            found = -1
            while pos > 0:
                read_size = min(chunk_size, pos)
                pos -= read_size
                f.seek(pos)
                chunk = f.read(read_size)
                nl = chunk.rfind(b"\n")
                if nl != -1:
                    found = pos + nl + 1
                    break
            f.truncate(0 if found == -1 else found)
        f.seek(0)
        lines = 0
        while True:
            buf = f.read(1048576)
            if not buf:
                break
            lines += buf.count(b"\n")
    return lines


def generate_batch(filepath, batch_size, start_degree):
    start_index = sanitize_and_count_lines(filepath)
    d, local_offset = locate_position(start_index, start_degree)
    to_write = batch_size
    with open(filepath, "a", encoding="utf-8", buffering=1048576) as f:
        while to_write > 0:
            p_prefixes, p_vals, q_suffixes_by_pval, n_d = build_degree_tables(d)
            i = local_offset // n_d
            j = local_offset % n_d
            local_offset = 0
            while i < n_d and to_write > 0:
                prefix = p_prefixes[i]
                suffixes = q_suffixes_by_pval[p_vals[i]]
                row_end = min(n_d, j + to_write)
                while j < row_end:
                    chunk_end = min(row_end, j + CHUNK_LIMIT)
                    slice_q = suffixes[j:chunk_end]
                    f.write(prefix + prefix.join(slice_q))
                    to_write -= chunk_end - j
                    j = chunk_end
                i += 1
                j = 0
            d += 1


def main():
    generate_batch(OUTPUT_FILE, BATCH_SIZE, START_DEGREE)


if __name__ == "__main__":
    main()