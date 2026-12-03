import numpy as np
import matplotlib.pyplot as plt
import warnings
from sklearn.datasets import make_blobs, load_digits
from sklearn.preprocessing import StandardScaler, Normalizer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN, SpectralClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.neighbors import kneighbors_graph
from scipy.sparse.csgraph import connected_components
from matplotlib.colors import ListedColormap
import sklearn

PALETTE = np.array(["#002D5F", "#219E8F", "#E99A24", "#AF5C86", "#6E69B5", "#BD4E43"])
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})

def colours(labels):
    labels = np.asarray(labels)
    return np.where((labels < 0)[:, None], np.array([[.65, .65, .65, 1.]]),
                    np.array([plt.matplotlib.colors.to_rgba(c) for c in PALETTE])[np.maximum(labels, 0) % len(PALETTE)])

def safe_silhouette(X, labels):
    return silhouette_score(X, labels) if 2 <= len(set(labels)) < len(X) else np.nan

print("NumPy", np.__version__, "| scikit-learn", sklearn.__version__)
print("Fixed random seeds make the starting experiments reproducible.")

def fit_kmeans(X, k=3, init="k-means++", n_init=10, max_iter=100, seed=42, tol=1e-4):
    kmeans = KMeans(n_clusters=k, init=init, n_init=n_init, max_iter=max_iter, random_state=seed, tol=tol)
    kmeans.fit(X)
    return kmeans

try:
    tiny = np.array([[0.0, 0.0], [0.1, 0.0], [9.0, 9.0], [9.1, 9.0]])
    test = fit_kmeans(tiny, k=2, init='random', n_init=2, max_iter=15, seed=7, tol=0.001)
    assert test.cluster_centers_.shape == (2, 2), 'Requirement failed: test.cluster_centers_.shape == (2, 2)'
    assert len(test.labels_) == len(tiny), 'Requirement failed: len(test.labels_) == len(tiny)'
    assert test.n_init == 2 and test.max_iter == 15 and (test.random_state == 7), 'Requirement failed: test.n_init == 2 and test.max_iter == 15 and (test.random_state == 7)'
    assert test.init == 'random' and np.isclose(test.tol, 0.001), "Requirement failed: test.init == 'random' and np.isclose(test.tol, 0.001)"
    assert test.labels_[0] == test.labels_[1] and test.labels_[2] == test.labels_[3], 'Requirement failed: test.labels_[0] == test.labels_[1] and test.labels_[2] == test.labels_[3]'
    assert test.labels_[0] != test.labels_[2], 'Requirement failed: test.labels_[0] != test.labels_[2]'
    task1_ready = True
    print('Task 1 checks passed.')
except NotImplementedError as error:
    print(error, ', rerun this check.')
    
X1, _ = make_blobs(n_samples=300, centers=[[-2, -1], [0, 1], [2, -1]],
                  cluster_std=1.05, random_state=6)

def show_kmeans(k=3, init="k-means++", n_init=10, max_iter=100, seed=42, tol=1e-4):
    reference = fit_kmeans(X1, k=3, init="k-means++", n_init=20, max_iter=200, seed=42)
    trial = fit_kmeans(X1, k=k, init=init, n_init=n_init, max_iter=max_iter, seed=seed, tol=tol)
    gx, gy = np.meshgrid(np.linspace(-5, 5, 150), np.linspace(-4.5, 4.5, 150))
    grid = np.c_[gx.ravel(), gy.ravel()]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, model, title in zip(axes[:2], [reference, trial], ["Reference k=3", f"Your fit k={k}"]):
        regions = model.predict(grid).reshape(gx.shape)
        ax.contourf(gx, gy, regions, levels=np.arange(model.n_clusters+1)-.5,
                    cmap=ListedColormap(PALETTE[:model.n_clusters]), alpha=.13)
        ax.scatter(X1[:, 0], X1[:, 1], c=colours(model.labels_), s=14)
        ax.scatter(*model.cluster_centers_.T, c="black", marker="D", s=65, edgecolors="white")
        ax.set(title=title, xlabel="Feature 1", ylabel="Feature 2", xlim=(-5, 5), ylim=(-4.5, 4.5))
    silhouettes = [safe_silhouette(X1, m.labels_) for m in [reference, trial]]
    mean_sq = [m.inertia_/len(X1) for m in [reference, trial]]
    axes[2].bar([0, 1], silhouettes, color=PALETTE[:2], width=.4, label="Silhouette")
    axes[2].set(xticks=[0, 1], xticklabels=["Reference", "Your fit"], ylabel="Silhouette", ylim=(-.1, 1))
    for position, value in enumerate(silhouettes):
        axes[2].text(position, value+.025, f"{value:.3f}", ha="center")
    axes[2].set_title("Silhouette comparison")
    axes[2].set_xlabel(f"WCSS/n: reference {mean_sq[0]:.3f}, your fit {mean_sq[1]:.3f}")
    plt.tight_layout(); plt.show()
    print(f"Your WCSS={trial.inertia_:.2f}, silhouette={silhouettes[1]:.3f}, "
          f"iterations={trial.n_iter_}, sizes={np.bincount(trial.labels_, minlength=k).tolist()}")
    if trial.n_iter_ >= max_iter:
        print("The iteration limit was reached. Compare with a larger limit before claiming convergence.")
    return trial

if task1_ready:
    trial1 = show_kmeans(k=3, init="random", n_init=1, max_iter=2, seed=5, tol=1e-4)
else:
    print("Error: Array Failure.")
    
if task1_ready:
    try:
        import importlib
        widgets = importlib.import_module("ipywidgets")
        from IPython.display import display
        panel1 = widgets.interactive(show_kmeans, {"manual": True, "manual_name": "Run experiment"},
            k=widgets.IntSlider(value=3, min=2, max=6, description="k", continuous_update=False),
            init=widgets.Dropdown(options=["random", "k-means++"], value="random"),
            n_init=widgets.IntSlider(value=1, min=1, max=20, description="Restarts", continuous_update=False),
            max_iter=widgets.IntSlider(value=2, min=1, max=100, description="Iterations", continuous_update=False),
            seed=widgets.IntSlider(value=5, min=0, max=25, description="Seed", continuous_update=False),
            tol=widgets.SelectionSlider(options=[1e-6, 1e-4, 1e-2, .1], value=1e-4, description="Tolerance"))
        display(panel1)
    except ImportError:
        print("Optional widgets unavailable. Edit the settings in the preceding cell.")

def fit_gmm(X, components=3, covariance="full", reg_covar=1e-6, seed=42):
    GaussianMixture = sklearn.mixture.GaussianMixture
    fit_gmm = GaussianMixture(n_components=components, covariance_type=covariance,
                            reg_covar=reg_covar, n_init=5, random_state=seed)
    fit_gmm.fit(X)
    return fit_gmm

try:
    tiny, _ = make_blobs(n_samples=50, centers=2, random_state=5)
    check = fit_gmm(tiny, components=2, covariance='diag', reg_covar=0.01, seed=7)
    assert check.n_components == 2 and check.covariance_type == 'diag', "Requirement failed: check.n_components == 2 and check.covariance_type == 'diag'"
    assert check.n_init == 5 and check.random_state == 7 and np.isclose(check.reg_covar, 0.01), 'Requirement failed: check.n_init == 5 and check.random_state == 7 and np.isclose(check.reg_covar, 0.01)'
    assert check.predict_proba(tiny).shape == (50, 2), 'Requirement failed: check.predict_proba(tiny).shape == (50, 2)'
    assert np.allclose(check.predict_proba(tiny).sum(axis=1), 1), 'Requirement failed: np.allclose(check.predict_proba(tiny).sum(axis=1), 1)'
    task2_ready = True
    print('Task 2 checks passed.')
except NotImplementedError as error:
    print(error, ', rerun this check.')
    
raw2, truth2 = make_blobs(n_samples=450, random_state=170)
raw2 = raw2 @ np.array([[.6, -.6], [-.4, .8]])
X2 = StandardScaler().fit_transform(raw2)

def show_gmm(covariance="full", reg_covar=1e-6, components=3):
    km = KMeans(n_clusters=3, n_init=20, random_state=42).fit(X2)
    gm = fit_gmm(X2, components=components, covariance=covariance, reg_covar=reg_covar)
    labels = gm.predict(X2)
    gx, gy = np.meshgrid(np.linspace(X2[:, 0].min()-.5, X2[:, 0].max()+.5, 140),
                         np.linspace(X2[:, 1].min()-.5, X2[:, 1].max()+.5, 140))
    grid = np.c_[gx.ravel(), gy.ravel()]
    confidence = gm.predict_proba(grid).max(axis=1).reshape(gx.shape)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, lab, title in zip(axes[:3], [truth2, km.labels_, labels],
                             ["Known generating modes", "K-means", f"GMM: {covariance}"]):
        ax.scatter(X2[:, 0], X2[:, 1], c=colours(lab), s=10)
        ax.set(title=title, xlabel="Standardised sensor 1", ylabel="Standardised sensor 2")
        ax.set_xlim(gx.min(), gx.max()); ax.set_ylim(gy.min(), gy.max())
    im = axes[3].pcolormesh(gx, gy, confidence, cmap="viridis", vmin=1/components, vmax=1, shading="auto")
    axes[3].scatter(X2[:, 0], X2[:, 1], s=2, c="white", alpha=.35)
    axes[3].set(title="Largest GMM responsibility", xlabel="Standardised sensor 1", ylabel="Standardised sensor 2")
    fig.colorbar(im, ax=axes[3], fraction=.046)
    plt.tight_layout(); plt.show()
    print(f"K-means ARI: {adjusted_rand_score(truth2, km.labels_):.3f}")
    print(f"GMM ARI: {adjusted_rand_score(truth2, labels):.3f}; EM converged: {gm.converged_}")
    print("Group colours are arbitrary. Compare shapes and ARI rather than colour IDs.")
    return km, gm

if task2_ready:
    models2 = show_gmm(covariance="full", reg_covar=1e-6, components=3)
else:
    print("Error: Sample failure.")
    
if task2_ready:
    try:
        import importlib
        widgets = importlib.import_module("ipywidgets")
        from IPython.display import display
        panel2 = widgets.interactive(show_gmm, {"manual": True, "manual_name": "Run experiment"},
            covariance=widgets.Dropdown(options=["full", "tied", "diag", "spherical"], value="full"),
            reg_covar=widgets.SelectionSlider(options=[1e-6, .01, .1, 1.], value=1e-6, description="Regulariser"),
            components=widgets.IntSlider(value=3, min=2, max=5, description="Components", continuous_update=False))
        display(panel2)
    except ImportError:
        print("Optional widgets unavailable. Edit the show_gmm arguments above.")
        
def fit_density(X, eps=.25, min_samples=5):
    db_scan = DBSCAN(eps=eps, min_samples=min_samples)
    db_scan.fit(X)
    fit_predict = db_scan.fit_predict(X)
    return db_scan.labels_

def fit_spectral(X, groups=4, neighbours=10, seed=42):
    spectral = SpectralClustering(n_clusters=groups, affinity='nearest_neighbors', n_neighbors=neighbours, random_state=seed)
    return spectral.fit_predict(X)

try:
    tiny, _ = make_blobs(n_samples=40, centers=[[0, 0], [5, 5]], cluster_std=0.08, random_state=2)
    den = fit_density(tiny, eps=0.4, min_samples=3)
    assert den.shape == (40,) and len(set(den) - {-1}) == 2, 'Requirement failed: den.shape == (40,) and len(set(den) - {-1}) == 2'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        spe = fit_spectral(tiny, groups=2, neighbours=6, seed=7)
    assert spe.shape == (40,) and len(set(spe)) == 2, 'Requirement failed: spe.shape == (40,) and len(set(spe)) == 2'
    task3_ready = True
    print('Task 3 checks passed.')
except NotImplementedError as error:
    print(error, ', rerun this check.')
    
digits = load_digits()
eligible = np.flatnonzero(np.isin(digits.target, [0, 1, 6, 7]))
selected = np.random.default_rng(42).choice(eligible, 500, replace=False)
images3 = digits.images[selected]
truth3 = digits.target[selected]  # Evaluation only. Never passed to a fit function.
normalised = Normalizer().fit_transform(digits.data[selected])
X3 = PCA(n_components=12, random_state=42).fit_transform(normalised)
view3 = PCA(n_components=2, random_state=42).fit_transform(X3)
truth3_display = np.searchsorted(np.array([0, 1, 6, 7]), truth3)
fig, axes = plt.subplots(2, 8, figsize=(10, 3))
for ax, image in zip(axes.flat, images3[:16]):
    ax.imshow(image, cmap="gray_r", vmin=0, vmax=16); ax.axis("off")
fig.suptitle("Real handwritten images used in Task 3")
plt.tight_layout(); plt.show()

def show_digits(eps=.25, min_samples=5, neighbours=10, groups=4):
    density = fit_density(X3, eps=eps, min_samples=min_samples)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        spectral = fit_spectral(X3, groups=groups, neighbours=neighbours, seed=42)
    graph = kneighbors_graph(X3, n_neighbors=neighbours, include_self=True)
    graph = .5*(graph + graph.T)
    graph_components = connected_components(graph, directed=False, return_labels=False)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, labels, title in zip(axes, [truth3_display, density, spectral],
                                ["Known digit labels", "DBSCAN", "Spectral clustering"]):
        ax.scatter(view3[:, 0], view3[:, 1], c=colours(labels), s=14, alpha=.8)
        ax.set(title=title, xlabel="Display PC1", ylabel="Display PC2")
    plt.tight_layout(); plt.show()
    assigned = density >= 0
    coverage = assigned.mean()
    cluster_count = len(set(density) - {-1})
    assigned_ari = adjusted_rand_score(truth3[assigned], density[assigned]) if assigned.sum() > 1 and cluster_count > 1 else np.nan
    all_ari = adjusted_rand_score(truth3, density)
    spectral_ari = adjusted_rand_score(truth3, spectral)
    print(f"DBSCAN: {cluster_count} groups; coverage={coverage:.1%}; noise={np.sum(~assigned)} images")
    print(f"DBSCAN assigned-only ARI={assigned_ari:.3f}; all-image ARI={all_ari:.3f}")
    print(f"Spectral: {groups} requested groups; all-image ARI={spectral_ari:.3f}")
    print(f"Nearest-neighbour graph has {graph_components} connected components.")
    if caught:
        print("Graph warning recorded. Inspect the component count and sensitivity to neighbour choice.")
    print("Noise is a density judgement, not a verified image error or a new digit category.")
    review = np.flatnonzero(~assigned)[:8]
    if len(review):
        fig, axes = plt.subplots(1, len(review), figsize=(max(3, len(review)*1.15), 1.8), squeeze=False)
        for ax, row in zip(axes.flat, review):
            ax.imshow(images3[row], cmap="gray_r", vmin=0, vmax=16)
            ax.set_title(f"digit {truth3[row]}", fontsize=9); ax.axis("off")
        fig.suptitle("Examples DBSCAN marked as noise. Labels revealed for review.")
        plt.tight_layout(); plt.show()
    return density, spectral

if task3_ready:
    labels3 = show_digits(eps=.25, min_samples=5, neighbours=10, groups=4)
else:
    print("Error: Blobs failed to initialize.")
    
if task3_ready:
    try:
        import importlib
        widgets = importlib.import_module("ipywidgets")
        from IPython.display import display
        panel3 = widgets.interactive(show_digits, {"manual": True, "manual_name": "Run experiment"},
            eps=widgets.FloatSlider(value=.25, min=.15, max=.4, step=.025, description="eps", continuous_update=False),
            min_samples=widgets.IntSlider(value=5, min=3, max=15, description="Min count", continuous_update=False),
            neighbours=widgets.IntSlider(value=10, min=5, max=30, step=5, description="Neighbours", continuous_update=False),
            groups=widgets.IntSlider(value=4, min=2, max=6, description="Groups", continuous_update=False))
        display(panel3)
    except ImportError:
        print("Optional widgets unavailable. Edit the show_digits arguments above.")