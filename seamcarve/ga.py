
import numpy as np

def random_seam_h(H, W):
    """Generate a valid 8-connected horizontal seam (y-per-column)."""
    y = np.zeros(W, dtype=np.int32)
    y[0] = np.random.randint(0, H)
    for x in range(1, W):
        prev = y[x-1]
        y[x] = np.random.choice([prev, max(prev-1,0), min(prev+1,H-1)])
    return y

def repair(seam, H):
    """Clamp and enforce |dy|<=1 adjacency."""
    W=len(seam); seam[0]=np.clip(seam[0],0,H-1)
    for x in range(1,W):
        d=seam[x]-seam[x-1]
        if d>1: seam[x]=seam[x-1]+1
        elif d<-1: seam[x]=seam[x-1]-1
        seam[x]=int(np.clip(seam[x],0,H-1))
    return seam

def crossover(p1, p2, H, pc=0.8):
    """Single-point crossover with repair."""
    W = len(p1)
    if np.random.rand() > pc:
        return p1.copy(), p2.copy()
    cx = np.random.randint(1, W-1)
    c1 = np.concatenate([p1[:cx], p2[cx:]]).astype(np.int32)
    c2 = np.concatenate([p2[:cx], p1[cx:]]).astype(np.int32)
    return repair(c1, H), repair(c2, H)

def mutate(s, H, pm=0.05):
    """Randomly perturb genes with clamp and repair."""
    s = s.copy()
    W = len(s)
    for x in range(W):
        if np.random.rand() < pm:
            s[x] += np.random.choice([-1,0,1])
    return repair(s, H)

def precompute_dist_to_centers(centers, H, W):
    """Manhattan distance from each (y,x) to nearest center (approx)."""
    if centers is None or len(centers)==0:
        return np.zeros((H,W), dtype=np.float32)
    Y, X = np.indices((H,W))
    dists = np.full((H,W), np.inf, dtype=np.float32)
    for (cy,cx) in centers:
        d = np.abs(Y-cy)+np.abs(X-cx)
        dists = np.minimum(dists, d)
    return dists

def make_fitness_fn(E, window_mask=None, centers=None, K_penalty=5.0, gamma_dist=0.1):
    """Fitness to MAXIMIZE = -energy - K*overlap + gamma*distance."""
    H, W = E.shape
    E = E.astype(np.float32)
    M = (window_mask.astype(bool) if window_mask is not None else np.zeros_like(E, dtype=bool))
    D = precompute_dist_to_centers(centers, H, W)

    def fitness(seam):
        seam = seam.astype(np.int64) if not np.issubdtype(seam.dtype, np.integer) else seam
        e = E[seam, np.arange(W)].sum()
        overlap = M[seam, np.arange(W)].sum()
        dist = D[seam, np.arange(W)].sum()
        cost = e + K_penalty*overlap - gamma_dist*dist
        return -float(cost)
    return fitness

def tournament_select(population, fit, k=3):
    idx = np.random.choice(len(population), size=k, replace=False)
    return population[idx[fit[idx].argmax()]].copy()

def optimize_horizontal(E, pop=50, gens=100, pc=0.8, pm=0.05, k=3, window_mask=None, centers=None,
                        K_penalty=5.0, gamma_dist=0.1):
    """Genetic optimization for a horizontal seam on energy map E in [0,1]."""
    H, W = E.shape
    fitness = make_fitness_fn(E, window_mask, centers, K_penalty, gamma_dist)
    population = np.array([random_seam_h(H, W) for _ in range(pop)], dtype=object)
    fit = np.array([fitness(s) for s in population], dtype=np.float32)
    for _ in range(gens):
        new = []
        while len(new) < pop:
            p1 = tournament_select(population, fit, k)
            p2 = tournament_select(population, fit, k)
            c1, c2 = crossover(p1, p2, H, pc)
            c1 = mutate(c1, H, pm); c2 = mutate(c2, H, pm)
            new.extend([c1, c2])
        population = np.array(new[:pop], dtype=object)
        fit = np.array([fitness(s) for s in population], dtype=np.float32)
    return population[int(fit.argmax())]
