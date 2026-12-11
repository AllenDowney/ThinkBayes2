---
jupyter:
  jupytext:
    formats: ipynb,md
    split_at_heading: true
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.19.5
  kernelspec:
    display_name: Python 3 (ipykernel)
    language: python
    name: python3
---

# Estimating Abundance from Detections

Suppose you want to know how many birds of a particular species live in an area.
Counting them is hard: birds move around, hide, and look alike, so it is easy to miss some and count others twice.
It is much easier to record whether you saw or heard the species at all.

So here is the question this notebook explores: if we visit a set of sites repeatedly, and record only whether the species was detected on each visit, can we estimate how many birds there are?

Surprisingly, the answer is yes -- under some assumptions.
The model that makes it possible is the Royle-Nichols model, from [Royle and Nichols](https://doi.org/10.1890/0012-9658(2003)084[0777:EAFRPA]2.0.CO;2) (*Ecology*, 2003).
It is also described in Royle and Dorazio, *Hierarchical Modeling and Inference in Ecology* (2008).

In this notebook we'll:

* Use a grid algorithm to compute the posterior distribution of the model parameters, replicating the results in the paper.

* Estimate the number of birds at individual sites -- including sites where the species was never detected -- and the total across sites.

* Implement the model in PyMC two, first as a hierarchical model and then in a marginalized form that is more efficient.

Along the way we'll see why the sites have to be visited more than once, and what happens when the assumptions of the model are wrong.

```python tags=["remove-cell"]
# If we're running on Colab, update some libraries
# and install empiricaldist

import sys
IN_COLAB = 'google.colab' in sys.modules

if IN_COLAB:
    %pip install -q --upgrade "pymc>=6" "arviz>=1.1" nutpie "matplotlib>=3.11" empiricaldist
```

```python tags=["remove-cell"]
# Get utils.py

from os.path import basename, exists

def download(url):
    filename = basename(url)
    if not exists(filename):
        from urllib.request import urlretrieve
        local, _ = urlretrieve(url, filename)
        print('Downloaded ' + local)

download('https://github.com/AllenDowney/ThinkBayes2/raw/master/soln/utils.py')
```

```python tags=["remove-cell"]
# Display NumPy scalars as plain numbers
import numpy as np
np.set_printoptions(legacy='1.25')
```

```python
import numpy as np
import matplotlib.pyplot as plt

from empiricaldist import Pmf
from utils import decorate
```

## The Royle-Nichols model

Suppose we visit each of $R$ sites $T$ times, and on each visit we record whether we detected the species.
For site $i$, the data is $y_i$, the number of visits with a detection.

The model makes three assumptions:

* The number of individuals at site $i$, $N_i$, follows a Poisson distribution with mean $\lambda$, the same for all sites, and the sites are independent.

* The number of individuals at each site doesn't change over the course of the survey.

* On each visit, each individual is detected with probability $r$, independently of the others and of other visits.

We detect the species on a visit if we detect at least one individual, so the probability of a detection at site $i$ is

$$p_i = 1 - (1 - r)^{N_i}$$

The more birds there are, the more likely we are to detect at least one.

Given $N_i$, the number of detections follows a binomial distribution:

$$y_i \sim \mathrm{Binomial}(T, p_i)$$

But we don't know $N_i$.
To compute the probability of $y_i$ given only the parameters, $\lambda$ and $r$, we have to add up the possibilities, weighted by their Poisson probabilities:

$$P(y_i \mid \lambda, r) = \sum_{n=0}^\infty \mathrm{Poisson}(n; \lambda) ~ \mathrm{Binomial}(y_i; T, 1 - (1-r)^n)$$

In practice we stop the sum at a value of $n$ large enough that the remaining terms are negligible.
Summing over an unobserved variable like this is called **marginalizing**; it will come up several times in this notebook.

The following function computes this distribution for all possible values of $y$, from $0$ to $T$.

```python
from scipy.stats import poisson, binom

ns = np.arange(70)

def pmf_detections(lam, r, T):
    """Distribution of the number of detections at a site.

    lam: mean number of individuals per site
    r: probability of detecting each individual on each visit
    T: number of visits

    returns: array of probabilities for 0..T detections
    """
    ks = np.arange(T + 1)
    ps = 1 - (1 - r) ** ns
    # rows are numbers of detections, columns are possible values of n
    likelihood = binom.pmf(ks[:, None], T, ps[None, :])
    prior_n = poisson.pmf(ns, lam)
    return likelihood @ prior_n
```

As an example, suppose the mean number of birds per site is 0.5, and each bird is detected with probability 0.2 on each visit.
Here's the distribution of detections in 11 visits.

```python
dist = pmf_detections(0.5, 0.2, T=11)

plt.bar(np.arange(12), dist)
decorate(xlabel='Number of detections', ylabel='PMF')
```

More than half of the sites have no detections -- some because they have no birds and some because we missed the birds that were there.
Separating those two kinds of zeros is the central problem.

One consequence of the model is that a site is occupied -- meaning it has at least one bird -- with probability

$$\psi = P(N_i > 0) = 1 - e^{-\lambda}$$

So if we can estimate $\lambda$, we can estimate the probability that a site is occupied.

Now suppose we have data from $R$ sites.
Because the sites are independent, the likelihood of the data is the product of the probabilities for the sites.
Sites with the same number of detections contribute the same factor, so we can summarize the data with a frequency table: $f_k$ is the number of sites with $k$ detections.
Then the log-likelihood is

$$\log L(\lambda, r) = \sum_k f_k \log P(y=k \mid \lambda, r)$$

Here's a function that computes it.

```python
def log_likelihood(lam, r, freqs):
    """Log-likelihood of a frequency table of detections.

    freqs: number of sites with 0..T detections
    """
    T = len(freqs) - 1
    probs = pmf_detections(lam, r, T)
    observed = freqs > 0
    return np.sum(freqs[observed] * np.log(probs[observed]))
```

## Why visit more than once?

Before we look at real data, let's see why the sites have to be visited more than once.

With a single visit, the probability of no detection at a site is

$$P(y = 0 \mid \lambda, r) = \sum_n \mathrm{Poisson}(n; \lambda) (1-r)^n = e^{-\lambda r}$$

The second step follows from the probability generating function of the Poisson distribution.
This result means that, with one visit, the probability of the data depends on $\lambda$ and $r$ only through their product, $\lambda r$.
That means we can't distinguish between a large number of birds that are hard to detect and a small number of birds that are easy to detect.
No matter how many sites we survey, one visit to each can tell us about $\lambda r$, but not about $\lambda$ and $r$ separately.

With repeated visits, the situation is different.
If there are many birds that are hard to detect, we expect more sites with detections on some visits and not others.
If there are only a few birds, but they are easy to detect, we expect more sites with detections often or never.
So the *shape* of the distribution of detections carries information about $\lambda$ and $r$ separately.

To see the difference, let's simulate data from the model and compute the posterior distribution of the parameters with one visit and with eleven.

I'll use uniform priors, with $\lambda$ from 0 to 3 birds per site and $r$ from 0 to 0.5.

```python
from utils import make_uniform, make_joint

lams = np.linspace(0, 3, 61)
rs = np.linspace(0, 0.5, 51)

prior_lam = make_uniform(lams, name='lam')
prior_r = make_uniform(rs, name='r')
prior = make_joint(prior_r, prior_lam)
prior.shape
```

`make_joint` returns a `DataFrame` that represents the joint distribution of $\lambda$ and $r$, with values of $\lambda$ down the rows and values of $r$ across the columns.

To compute the posterior, we need the likelihood of the data for every pair of parameters in the grid.
The distribution of detections depends only on the parameters, not the data, so we can compute it once for every point in the grid and reuse it.

```python
def make_detection_table(lams, rs, T):
    """Distribution of detections for each point in the grid.

    returns: array with shape (T+1, len(lams), len(rs))
    """
    table = np.empty((T + 1, len(lams), len(rs)))
    for i, lam in enumerate(lams):
        for j, r in enumerate(rs):
            table[:, i, j] = pmf_detections(lam, r, T)
    return table
```

Then for a given frequency table, the log-likelihood for every point in the grid is a weighted sum of the log probabilities.
We multiply each layer of the table by the number of sites with that many detections, and add up the layers.

For values of $k$ where the frequency is 0, that means there were no sites with $k$ detections.
That value of $k$ is not part of the data -- its factor in the likelihood is $P(y=k)^0 = 1$, whatever the parameters.
So we leave those values out of the computation.

At the edges of the grid, where $\lambda=0$ or $r=0$, the probability of any detections is 0, so the log-likelihood is $-\infty$ and the likelihood is 0.

```python
def grid_update(prior, table, freqs):
    """Compute the posterior distribution on the grid.

    prior: DataFrame with lam down the rows and r across the columns
    table: array from make_detection_table
    freqs: number of sites with 0..T detections

    returns: DataFrame
    """
    observed = freqs > 0
    with np.errstate(divide='ignore'):
        log_table = np.log(table[observed])
    f = freqs[observed][:, None, None]
    loglike = (f * log_table).sum(axis=0)
    like = np.exp(loglike - loglike.max())
    posterior = prior * like
    return posterior / posterior.to_numpy().sum()
```

Now let's simulate 50 sites with $\lambda = 0.55$ and $r = 0.18$, which are close to the estimates we'll get from real data in the next section.
We'll use the same birds for both simulations, visiting each site once in the first and eleven times in the second.

```python
rng = np.random.default_rng(17)

R = 50
lam_true, r_true = 0.55, 0.18
N_sim = rng.poisson(lam_true, size=R)
p_sim = 1 - (1 - r_true) ** N_sim

y1 = rng.binomial(1, p_sim)
y11 = rng.binomial(11, p_sim)

freqs1 = np.bincount(y1, minlength=2)
freqs11 = np.bincount(y11, minlength=12)
freqs1, freqs11
```

Here are the posterior distributions.

```python
table1 = make_detection_table(lams, rs, T=1)
table11 = make_detection_table(lams, rs, T=11)

posterior1 = grid_update(prior, table1, freqs1)
posterior11 = grid_update(prior, table11, freqs11)
```

```python
from utils import plot_contour

def plot_ridge(product, rs, **options):
    """Plot the curve where lam * r = product.

    product: value of lam * r
    rs: values of r where the curve is plotted
    options: passed to plt.plot
    """
    options = dict(ls=':', color='gray') | options
    xs = rs[rs > 0]
    plt.plot(xs, product / xs, **options)

plt.figure(figsize=(9, 4))

plt.subplot(1, 2, 1)
plot_contour(posterior1)
plot_ridge(lam_true * r_true, rs)
decorate(title='One visit', ylim=[0, 3])

plt.subplot(1, 2, 2)
plot_contour(posterior11)
plot_ridge(lam_true * r_true, rs)
decorate(title='Eleven visits', ylim=[0, 3])
```

The dotted line shows the curve where $\lambda r$ equals its true value, $0.55 \times 0.18 \approx 0.1$.

With one visit, the contours of the posterior distribution follow curves where $\lambda r$ is constant: the data rule out combinations of $\lambda$ and $r$ where the product is too big, but along each curve they can't tell the difference.
In this simulation, birds were detected at only 1 of the 50 sites on the single visit, so the posterior favors values of $\lambda r$ below the true value -- but even with more data, the shape would be the same.

With eleven visits, the posterior is concentrated in one part of the ridge, near the true values.
Repeated visits make it possible to estimate abundance.

## The catbird data

As an example, we'll use data from [Royle and Nichols](https://doi.org/10.1890/0012-9658(2003)084[0777:EAFRPA]2.0.CO;2), who analyzed detections of gray catbirds along one route of the North American Breeding Bird Survey in New Hampshire in 1991.
The sites in this survey are 50 stops along the route, each surveyed 11 times by the same observer.
Here's the number of sites where catbirds were detected on 0 to 11 visits.

```python
num_visits = 11
freqs = np.array([31, 5, 5, 5, 2, 0, 1, 1, 0, 0, 0, 0])
freqs.sum()
```

Catbirds were detected at 19 of the 50 sites, never more than 7 times.

Before we compute the posterior distribution, we'll replicate the maximum likelihood estimates from the paper.
The following function computes the negative log-likelihood, which we can minimize with SciPy.

```python
from scipy.optimize import minimize

def neg_log_likelihood(params, freqs):
    lam, r = params
    return -log_likelihood(lam, r, freqs)

result = minimize(neg_log_likelihood, x0=[0.5, 0.2], args=(freqs,),
                  bounds=[(0.01, 3), (0.01, 0.5)])
lam_mle, r_mle = result.x
lam_mle, r_mle, result.fun
```

Royle and Nichols report $\hat\lambda = 0.546$ and $\hat r = 0.179$ (Table 1, model M1).
Our results agree.

Now here's the posterior distribution on the grid.

```python
table = table11
posterior = grid_update(prior, table, freqs)
```

```python
from utils import joint_plot

joint_plot(posterior)
```

Because the prior is uniform, the maximum of the joint posterior is at the maximum of the likelihood -- within the precision of the grid -- so it should be close to the MLE.

```python
posterior.stack().idxmax()
```

Here are the medians and 90% credible intervals from the posterior distributions of $\lambda$ and $r$.

```python
from utils import marginal

posterior_lam = marginal(posterior, 1)
posterior_r = marginal(posterior, 0)

def describe(pmf):
    """Median and 90% credible interval, rounded to 3 digits."""
    median = round(float(pmf.median()), 3)
    ci = np.round(pmf.credible_interval(0.9), 3)
    return median, ci

describe(posterior_lam), describe(posterior_r)
```

From the posterior distribution of $\lambda$ we can compute the posterior distribution of $\psi = 1 - e^{-\lambda}$, which is the probability that a site is occupied.

```python
posterior_psi = Pmf(posterior_lam.ps, 1 - np.exp(-posterior_lam.qs))
describe(posterior_psi)
```

The posterior median is about 0.45, with a 90% credible interval from 0.33 to 0.57, compared to 0.38 for the observed proportion of sites with at least one detection (19 out of 50).
So the model estimates that some sites with no detections are occupied by catbirds that were never detected.

### Checking the bounds of the prior

The bounds of the prior need some thought.
As $\lambda$ increases and $r$ decreases, with their product fixed, the likelihood does not go to zero; it approaches the likelihood of a model where every site is occupied and all sites have the same probability of detection.
So if we used a uniform prior for $\lambda$ with no upper bound, the posterior distribution would not be proper.

The bounds I chose are plausible for this example, but to check that they don't determine the results, let's run the update again with wider bounds.

```python
lams_wide = np.linspace(0, 12, 241)
rs_wide = np.linspace(0, 1, 101)

prior_wide = make_joint(make_uniform(rs_wide, name='r'),
                        make_uniform(lams_wide, name='lam'))
table_wide = make_detection_table(lams_wide, rs_wide, T=num_visits)
posterior_wide = grid_update(prior_wide, table_wide, freqs)

describe(marginal(posterior_wide, 1)), describe(marginal(posterior_wide, 0))
```

The results are the same, so the bounds we started with are wide enough.
With $\lambda$ as large as 12, the probability of more than 69 birds at a site is negligible, so stopping the sum at $n=69$ is sufficient.

## How many birds are there?

The purpose of this method is to estimate abundance, so let's do it.
As an example, consider a site with 4 detections.

Given the parameters, the prior distribution of $n$ at the site is Poisson with mean $\lambda$, and the likelihood of 4 detections is binomial with $p = 1 - (1-r)^n$.
So the conditional posterior distribution of $n$ is proportional to their product.

```python
def conditional_n(y, lam, r, T=num_visits):
    """Posterior distribution of n at a site with y detections, given the parameters."""
    ps = 1 - (1 - r) ** ns
    unnorm = poisson.pmf(ns, lam) * binom.pmf(y, T, ps)
    return Pmf(unnorm / unnorm.sum(), ns)
```

Royle and Nichols compute this distribution using the maximum likelihood estimates of the parameters.
This is sometimes called a "plug-in" estimate.

```python
plug_in4 = conditional_n(4, lam_mle, r_mle)
plug_in4.mean()
```

But we're not sure about the values of the parameters, and the plug-in estimate doesn't take that uncertainty into account.
To get the posterior distribution of $n$, we compute the conditional distribution for every pair of parameters in the grid, and make a mixture, weighting each one by its posterior probability.

Pairs with posterior probability 0, which happens at the edges of the grid, have no effect on the mixture, so we skip them.

```python
from utils import make_mixture

def posterior_n_given_y(y, posterior):
    """Posterior distribution of n at a site with y detections."""
    series = posterior.stack()
    series = series[series > 0]
    pmf_seq = [conditional_n(y, lam, r) for lam, r in series.index]
    return make_mixture(series, pmf_seq)
```

```python
posterior_n4 = posterior_n_given_y(4, posterior)
posterior_n4.mean()
```

Here's what the posterior distribution looks like, compared to the plug in estimate.

```python
plug_in4.bar(alpha=0.5, label='plug-in')
posterior_n4.plot(color='C1', marker='o', label='posterior')
decorate(xlabel='Number of birds', ylabel='PMF', xlim=[-0.5, 8.5])
```

The posterior distribution is a little wider and has a longer tail than the plug-in estimate, because it includes uncertainty about the parameters.

We can use the same functions to estimate the number of birds at sites where there were no detections, first with a plug-in estimate and then with posterior distribution of the parameters.

```python
plug_in0 = conditional_n(0, lam_mle, r_mle)
posterior_n0 = posterior_n_given_y(0, posterior)

plug_in0.mean(), posterior_n0.mean()
```

For sites with no detections, the posterior distribution of $n$ has a simple form.
Given the parameters, the probability that a bird is never detected in $T$ visits is $q = (1-r)^T$, so if there are $n$ birds, the probability that none of them is detected is $q^n$.
That's the likelihood of the data, $y = 0$.
Multiplying by the Poisson prior, we get

$$P(n \mid y=0) \propto \frac{\lambda^n e^{-\lambda}}{n!} q^n \propto \frac{(\lambda q)^n}{n!}$$

which is a Poisson distribution with mean $\lambda q$.
So at a site where we saw nothing, the number of birds is still Poisson, with the mean reduced by the factor $q$.
We can use this result to check the computation.

```python
np.allclose(plug_in0.ps, poisson.pmf(ns, lam_mle * (1 - r_mle) ** num_visits))
```

Here's the posterior probability that a site with no detections is occupied.

```python
1 - posterior_n0[0]
```

Even after 11 visits with no detections, there's about an 8% chance that a site is occupied.
With 31 sites like that, we expect a few of them to have birds we never detected.

### Total abundance

Finally, let's estimate the total number of birds at the 50 sites.

Adding up the posterior means for the sites gives the posterior mean of the total, but to get the distribution of the total we need more than the site-by-site distributions.
Given the parameters, the numbers of birds at different sites are independent.
But the parameters are uncertain, and sites share the same parameters, so after we account for that uncertainty they are not independent: if $\lambda$ is high, every site is likely to have more birds.

So we'll use sampling: we'll draw pairs of parameters from the joint posterior distribution, then for each pair draw the number of birds at each site from its conditional distribution, and add them up.

```python
def sample_total(lam_draws, r_draws, freqs, rng):
    """Sample the total number of birds, given draws of the parameters."""
    totals = np.zeros(len(lam_draws), dtype=int)
    for y, f in enumerate(freqs):
        if f == 0:
            continue
        for i, (lam, r) in enumerate(zip(lam_draws, r_draws)):
            pmf = conditional_n(y, lam, r)
            totals[i] += rng.choice(ns, size=f, p=pmf.ps).sum()
    return totals
```

```python
series = posterior.stack()
index = rng.choice(len(series), size=1000, p=series.to_numpy())
lam_draws = series.index.get_level_values('lam')[index]
r_draws = series.index.get_level_values('r')[index]

totals_grid = sample_total(lam_draws, r_draws, freqs, rng)
posterior_total = Pmf.from_seq(totals_grid)
describe(posterior_total)
```

```python
posterior_total.bar()
decorate(xlabel='Total number of birds at 50 sites', ylabel='PMF')
```

According to the model, the posterior median is 28, with a 90% credible interval from 22 to 38.
The total can't be less than 19, because birds were detected at 19 sites -- under the assumptions of the model, each of them has at least one bird.

## A hierarchical model in PyMC

For this problem, the grid algorithm is a reasonably efficient -- it takes just a few seconds to run on a basic laptop.
But it is complicated by marginalization; that is, summing over the possible values of $n$.

As an alternative, we'll consider two ways to implement this model in PyMC.
The first is a straightforward representation of the model.
```python
import pymc as pm

ys = np.repeat(np.arange(len(freqs)), freqs)

with pm.Model() as model:
    r = pm.Uniform('r', 0, 0.5)
    lam = pm.Uniform('lam', 0, 3)
    n = pm.Poisson('n', mu=lam, shape=len(ys))
    p = 1 - (1 - r) ** n
    y = pm.Binomial('y', n=num_visits, p=p, observed=ys)
    total = pm.Deterministic('total', n.sum())

pm.model_to_graphviz(model)
```

The model is concise, but it has 50 discrete variables, one for each site.
PyMC can't sample discrete variables with the NUTS sampler, so it uses a Metropolis sampler, which is not very efficient.

```python
with model:
    idata = pm.sample(2000, tune=2000, random_seed=17, progressbar=False)
```

On a basic laptop, the sampler takes about 6 seconds.
The results are consistent with the grid algorithm.

```python
import arviz as az

summary = az.summary(idata, var_names=['lam', 'r', 'total'])
summary
```

The sampling diagnostics are not perfect, but pretty good.
And because the model includes the number of birds at each site, we get their posterior distributions directly.
For example, here's the posterior distribution of $n$ for a site with 4 detections, compared to the result from the grid.

```python
n_samples = az.extract(idata, var_names='n')

def pmf_from_site(y):
    """Posterior distribution of n for the first site with y detections."""
    sites = n_samples[ys == y]
    samples = sites[0]
    return Pmf.from_seq(samples)

posterior_n4.plot(color='gray', label='grid')
pmf_from_site(4).plot(ls='', marker='o', label='PyMC')
decorate(xlabel='Number of birds', ylabel='PMF', xlim=[-0.5, 8.5])
```

The differences are within the range we expect due to random sampling at this effective sample size.

The posterior distribution of the total is consistent with the one we computed by sampling from the grid.

```python
totals_pymc = az.extract(idata, var_names='total')
describe(Pmf.from_seq(totals_pymc)), describe(posterior_total)
```

PyMC records how long the sampler ran, not including the time it takes to compile the model.
Here's the sampling time, and the effective sample size per second for the two parameters.

```python
def efficiency(idata, summary):
    """Sampling time and effective sample size per second."""
    elapsed = idata.posterior.attrs['sampling_time']
    ess = summary.loc[['lam', 'r'], 'ess_bulk'].astype(float)
    return elapsed, (ess / elapsed).round(1).to_dict()

efficiency(idata, summary)
```

## Marginalization in PyMC

The hierarchical model is easy to write, but the discrete variables slow down sampling.
We can avoid them by doing in PyMC what we did on the grid: summing over the possible values of $n$, so the only parameters left are $\lambda$ and $r$, which are continuous.

In fact, we can do the same computation we did on the grid.
But SciPy functions like `binom.pmf` and `poisson.pmf` don't work with PyMC variables.
Instead, we'll use PyMC distribution objects and the following helper function.

```python
def pmf(dist, values):
    """Probabilities of values under a PyMC distribution.

    dist: PyMC distribution, like pm.Poisson.dist(mu=lam)
    values: array of values, broadcast against the parameters of dist

    returns: PyMC tensor of probabilities
    """
    log_probs = pm.logp(dist, values)
    return pm.math.exp(log_probs)
```

To write the likelihood, we have to think about what the data are.
If each of the 50 sites independently has $k$ detections with probability $P(y=k)$, the frequency table follows a multinomial distribution with those probabilities.
The log probability of the multinomial distribution is $\sum_k f_k \log P(y=k)$, plus a term that doesn't depend on the parameters -- so it is the log-likelihood we computed on the grid.

So we can compute the probabilities the same way as `pmf_detections`, and use `pm.Multinomial` with the frequency table as the observed data.

```python
ks = np.arange(num_visits + 1)

with pm.Model() as model_marg:
    r = pm.Uniform('r', 0, 0.5)
    lam = pm.Uniform('lam', 0, 3)

    # distribution of detections, as in pmf_detections
    ps = 1 - (1 - r) ** ns
    ps = pm.math.clip(ps, 1e-12, 1)
    abundance = pm.Poisson.dist(mu=lam)
    detections = pm.Binomial.dist(n=num_visits, p=ps)
    prior_n = pmf(abundance, ns)
    likelihood = pmf(detections, ks[:, None])
    probs = likelihood @ prior_n
    probs = probs / probs.sum()

    pm.Multinomial('freqs', n=freqs.sum(), p=probs, observed=freqs)
```

There are two more differences from the grid version.

First, if there are no birds at a site, $p$ is 0.
The probabilities are fine, but NUTS also needs the gradient of the log-likelihood with respect to the parameters, and that is not defined when $p$ is exactly 0.
So we use `clip` to keep $p$ from going below $10^{-12}$, which is small enough to have no noticeable effect on the results.

Second, because the sum stops at $n=69$, the probabilities don't quite add up to 1, so we normalize them.

```python
with model_marg:
    idata_marg = pm.sample(1000, random_seed=17, progressbar=False)

summary_marg = az.summary(idata_marg)
summary_marg
```

The results are consistent with the grid and the hierarchical model.
Here's how they compare in efficiency.

```python
efficiency(idata_marg, summary_marg)
```

The marginalized model yields more than 100 times as many effective samples per second as the hierarchical model.
The marginalized version also benefits from working with the frequency table, but most of the difference comes from marginalizing: we used what we learned from the grid algorithm to eliminate the discrete variables, leaving two continuous parameters that NUTS handles well.

The marginalized model doesn't include the number of birds at each site, but we can recover the distribution of the total from the posterior samples of the parameters, the same way we did with the grid.

```python
draws = az.extract(idata_marg, num_samples=1000, random_seed=17)
lam_draws = draws['lam'].to_numpy()
r_draws = draws['r'].to_numpy()
totals_marg = sample_total(lam_draws, r_draws, freqs, rng)
describe(Pmf.from_seq(totals_marg))
```

The frequency table works because all sites have the same parameters, so they are interchangeable.
If we wanted to let abundance or detection depend on characteristics of each site -- like habitat or weather -- we would need a likelihood for each site, which we could write with `pm.CustomDist` or `pm.Mixture`.

## What if the model is wrong?

Of course, these results depend on the assumptions of the model.

In the Royle-Nichols model, the only reason some sites are easier to detect than others is that they have more birds.
That's what allows the model to estimate abundance: when some sites are detected on many visits and others on few, the model attributes the difference to the number of birds.
But in the real world, detection also depends on vegetation, terrain, noise, the observer, and the behavior of the birds.
If detection varies from site to site for reasons that have nothing to do with abundance, the model has no way to know -- it will interpret any variation in detection as variation in abundance.

To see this effect, let's simulate a world where every site has exactly one bird, but the probability of detecting it varies from site to site.
We'll use the same design as the catbird survey, 50 sites and 11 visits.
For each site, the probability of detecting the bird on each visit is drawn from a beta distribution with mean 0.2, which is similar to the detection probabilities estimated for the catbird.

```python
rng_sim = np.random.default_rng(1)

def simulate_one_bird(rng, R=50, T=11):
    """Every site has one bird; detection varies between sites."""
    p = rng.beta(1, 4, size=R)
    y = rng.binomial(T, p)
    return np.bincount(y, minlength=T + 1)

freqs_sim = simulate_one_bird(rng_sim)
freqs_sim
```

In this world, the true mean number of birds per site is 1, and every site is occupied.
So, this world violates two assumptions of the model: detection varies between sites, and the number of birds is not Poisson -- it is exactly 1 everywhere.

Now let's fit the Royle-Nichols model.
With the original prior, the posterior distribution of $\lambda$ runs up against the upper bound at 3, so I'll use the wider prior from the check in the previous section, with $\lambda$ up to 12 and $r$ up to 1.

```python
posterior_sim = grid_update(prior_wide, table_wide, freqs_sim)
joint_plot(posterior_sim.loc[:6])
posterior_sim.loc[6.01:].to_numpy().sum()
```

```python
posterior_lam_sim = marginal(posterior_sim, 1)
posterior_psi_sim = Pmf(posterior_lam_sim.ps, 1 - np.exp(-posterior_lam_sim.qs))
describe(posterior_lam_sim), describe(posterior_psi_sim)
```

The plot shows values of $\lambda$ up to 6, which leaves out about 2% of the posterior probability.
I also checked that the results don't change if the upper bound on $\lambda$ is 24 or the grid for $r$ is finer.

The posterior median of $\lambda$ is about 2.5 birds per site, and the 90% credible interval, from about 1.6 to 4.8, does not contain the true value, 1.

The model fits the simulated data by explaining the variation in detection the only way it can: sites that were detected often must have several birds, and sites that were detected rarely or never must have few or none.

To produce enough sites with many detections, it needs a mean well above 1 -- and since the Poisson distribution puts some probability at 0, it also concludes that some sites are empty.
None of that is true; it is a consequence of the assumption that abundance is the only source of variation in detection.

## Discussion

The previous example shows that a model can produce a well-behaved posterior distribution -- one that is precise and computationally unproblematic -- that is nevertheless wrong, because the model's assumptions don't hold.

Earlier we saw that repeated visits resolve a problem *within* the model: with one visit, the data can't separate $\lambda$ and $r$, and with eleven they can.
But repeated visits don't necessarily tell us what causes the differences in detection between sites.

In the Royle-Nichols model, abundance is identifiable only if the key assumption of the model is true: that abundance is the only reason detection varies between sites.
If something else -- vegetation, noise, the observer, the behavior of the birds -- also affects detection, the model will read that variation as abundance.

This is a known problem in ecology.
[Royle](https://doi.org/10.1111/j.1541-0420.2005.00439.x) (*Biometrics*, 2006) points out that the number of individuals in the Royle-Nichols model "need not be interpreted as abundance per se" -- it can be seen as just one of several ways to model variation in detection, which can fit the same data equally well and lead to different conclusions.
[Link](https://doi.org/10.1111/j.0006-341X.2003.00129.x) (*Biometrics*, 2003) proves a general version of this result for capture-recapture studies.
A related model that uses counts instead of detections has been the subject of an active debate about when its estimates of abundance can be trusted.

What can be done?
The most common recommendation is to measure the factors that affect detection -- like weather, time of day, and habitat -- and include them in the model, so that variation in detection has somewhere to go other than abundance.
And when abundance is the goal, methods that use more information, like marking individuals, are more reliable.
