"""Segment and capsule distances in plain Python (no NumPy needed for the board itself)."""


def sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def along(a, d, t): return (a[0] + d[0] * t, a[1] + d[1] * t, a[2] + d[2] * t)
def norm(a): return dot(a, a) ** 0.5
def distance(a, b): return norm(sub(a, b))
def clamp(x): return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def segment_distance(p1, q1, p2, q2):
    """Smallest distance between segments p1-q1 and p2-q2 (Ericson, Real-Time Collision Detection, 5.1.9)."""
    d1, d2, r = sub(q1, p1), sub(q2, p2), sub(p1, p2)
    a, e, f = dot(d1, d1), dot(d2, d2), dot(d2, r)
    eps = 1e-12
    if a <= eps and e <= eps: return distance(p1, p2)
    if a <= eps: s, t = 0.0, clamp(f / e)
    else:
        c = dot(d1, r)
        if e <= eps: t, s = 0.0, clamp(-c / a)
        else:
            b = dot(d1, d2); denom = a * e - b * b
            s = clamp((b * f - c * e) / denom) if denom > eps else 0.0
            t = (b * s + f) / e
            if t < 0.0: t, s = 0.0, clamp(-c / a)
            elif t > 1.0: t, s = 1.0, clamp((b - c) / a)
    return distance(along(p1, d1, s), along(p2, d2, t))


def point_segment_distance(p, a, b): return segment_distance(p, p, a, b)


def path_distance(path_a, path_b):
    """Smallest distance between two polylines (lists of points; a single point is allowed)."""
    seg = lambda path: list(zip(path, path[1:])) or [(path[0], path[0])]
    return min(segment_distance(a0, a1, b0, b1) for a0, a1 in seg(path_a) for b0, b1 in seg(path_b))


def lockstep_distance(a0, a1, b0, b1, samples=21):
    """Both points move in a straight line over the same interval, at the same fraction of the way."""
    return min(distance(along(a0, sub(a1, a0), i / (samples - 1)), along(b0, sub(b1, b0), i / (samples - 1)))
               for i in range(samples))


def path_length(path): return sum(distance(a, b) for a, b in zip(path, path[1:]))
