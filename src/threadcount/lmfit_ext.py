"""Functions to extend classes Model, ModelResult, Parameters from package lmfit.

Importing this module also monkey-patches the performance changes that used to
live in the ``light_dev`` branch of the custom lmfit fork:

* numba-JIT'd ``Parameter.setup_bounds``;
* the fitting methods ``"fast_leastsq"`` and ``"fast_nelder"``
  (``Minimizer.leastsq_fast``/``nelder_fast``, ``Model.eval_fast`` and
  ``Model._residual_fast``).

The fast methods evaluate the model function directly as
``func(x, *args)``. They therefore require a plain :class:`lmfit.Model` (not a
``CompositeModel``) and every function argument must be a varying parameter
(a ``ValueError`` is raised for fixed or expression-constrained arguments).
``MinimizerResult.aic``/``bic`` keep their lmfit definitions; the fork's
``chisqr``-based versions are available as ``aic_real``/``bic_real``.
"""

import warnings
from copy import copy, deepcopy

import lmfit
import numpy as np
from lmfit import minimizer as _lmfit_minimizer
from lmfit.parameter import tiny as _lmfit_tiny
from numba import njit
from numpy import arcsin, inf, sin, sqrt
from scipy.linalg import LinAlgError, inv
from scipy.optimize import leastsq as _scipy_leastsq
from scipy.optimize import minimize as _scipy_minimize

# ---------------------------------------------------------------------------
# Numba-JIT'd bound-transform kernels (replicate the fork's performance patch).
# These are called by the monkey-patched Parameter.setup_bounds below.
# ---------------------------------------------------------------------------


@njit
def _from_internal_lower_bound(min_val, val):
    return min_val - 1.0 + sqrt(val * val + 1)


@njit
def _from_internal_upper_bound(max_val, val):
    return max_val + 1 - sqrt(val * val + 1)


@njit
def _from_internal_bound2(min_val, max_val, val):
    return min_val + (sin(val) + 1) * (max_val - min_val) / 2.0


def _numba_setup_bounds(self):
    """setup_bounds with numba-JIT'd inner kernels for performance.

    Drop-in replacement for lmfit.parameter.Parameter.setup_bounds.
    Logic is identical to the upstream method; only the three lambda
    assignments call @njit functions instead of doing the math inline,
    so the hot bound-transform path is JIT-compiled.
    """
    if self.min is None:
        self.min = -inf
    if self.max is None:
        self.max = inf
    if self.min == -inf and self.max == inf:
        self.from_internal = lambda val: float(val)
        _val = self._val
    elif self.max == inf:
        _min = self.min
        self.from_internal = lambda val: _from_internal_lower_bound(_min, val)
        _val = sqrt((self._val - self.min + 1.0) ** 2 - 1)
    elif self.min == -inf:
        _max = self.max
        self.from_internal = lambda val: _from_internal_upper_bound(_max, val)
        _val = sqrt((self.max - self._val + 1.0) ** 2 - 1)
    else:
        _min, _max = self.min, self.max
        self.from_internal = lambda val: _from_internal_bound2(_min, _max, val)
        _val = arcsin(2 * (self._val - self.min) / (self.max - self.min) - 1)
    if abs(_val) < _lmfit_tiny:
        _val = 0.0
    return float(_val)


def plot2(
    self,
    datafmt="o",
    fitfmt="-",
    initfmt="--",
    xlabel=None,
    ylabel=None,
    yerr=None,
    numpoints=None,
    fig=None,
    data_kws=None,
    fit_kws=None,
    init_kws=None,
    ax_res_kws=None,
    ax_fit_kws=None,
    fig_kws=None,
    show_init=False,
    parse_complex="abs",
    title=None,
):
    """Plot the fit results and residuals using matplotlib.

    The method will produce a matplotlib figure (if package available)
    with both results of the fit and the residuals plotted. If the fit
    model included weights, errorbars will also be plotted. To show
    the initial conditions for the fit, pass the argument
    ``show_init=True``.

    Parameters
    ----------
    datafmt : str, optional
        Matplotlib format string for data points.
    fitfmt : str, optional
        Matplotlib format string for fitted curve.
    initfmt : str, optional
        Matplotlib format string for initial conditions for the fit.
    xlabel : str, optional
        Matplotlib format string for labeling the x-axis.
    ylabel : str, optional
        Matplotlib format string for labeling the y-axis.
    yerr : numpy.ndarray, optional
        Array of uncertainties for data array.
    numpoints : int, optional
        If provided, the final and initial fit curves are evaluated
        not only at data points, but refined to contain `numpoints`
        points in total.
    fig : matplotlib.figure.Figure, optional
        The figure to plot on. The default is None, which means use
        the current pyplot figure or create one if there is none.
    data_kws : dict, optional
        Keyword arguments passed to the plot function for data points.
    fit_kws : dict, optional
        Keyword arguments passed to the plot function for fitted curve.
    init_kws : dict, optional
        Keyword arguments passed to the plot function for the initial
        conditions of the fit.
    ax_res_kws : dict, optional
        Keyword arguments for the axes for the residuals plot.
    ax_fit_kws : dict, optional
        Keyword arguments for the axes for the fit plot.
    fig_kws : dict, optional
        Keyword arguments for a new figure, if a new one is created.
    show_init : bool, optional
        Whether to show the initial conditions for the fit (default is
        False).
    parse_complex : {'abs', 'real', 'imag', 'angle'}, optional
        How to reduce complex data for plotting. Options are one of:
        `'abs'` (default), `'real'`, `'imag'`, or `'angle'`, which
        correspond to the NumPy functions with the same name.
    title : str, optional
        Matplotlib format string for figure title.

    Returns
    -------
    matplotlib.figure.Figure

    See Also
    --------
    ModelResult.plot_fit : Plot the fit results using matplotlib.
    ModelResult.plot_residuals : Plot the fit residuals using matplotlib.

    Notes
    -----
    The method combines `ModelResult.plot_fit` and
    `ModelResult.plot_residuals`.
    If `yerr` is specified or if the fit model included weights, then
    `matplotlib.axes.Axes.errorbar` is used to plot the data. If
    `yerr` is not specified and the fit includes weights, `yerr` set
    to ``1/self.weights``.
    If model returns complex data, `yerr` is treated the same way that
    weights are in this case.
    If `fig` is None then `matplotlib.pyplot.figure(**fig_kws)` is
    called, otherwise `fig_kws` is ignored.
    """
    import matplotlib as mpl
    from matplotlib import pyplot as plt

    if data_kws is None:
        data_kws = {}
    if fit_kws is None:
        fit_kws = {}
    if init_kws is None:
        init_kws = {}
    if ax_res_kws is None:
        ax_res_kws = {}
    if ax_fit_kws is None:
        ax_fit_kws = {}

    # make a square figure with side equal to the default figure's x-size
    figxsize = plt.rcParams["figure.figsize"][0]
    fig_kws_ = {"figsize": (figxsize, figxsize)}
    if fig_kws is not None:
        fig_kws_.update(fig_kws)

    if len(self.model.independent_vars) != 1:
        print(
            "Fit can only be plotted if the model function has one "
            "independent variable."
        )
        return False

    if not isinstance(fig, (plt.Figure, mpl.figure.SubFigure)):
        fig = plt.figure(**fig_kws_)

    gs = plt.GridSpec(nrows=2, ncols=1, height_ratios=[1, 4])
    ax_res = fig.add_subplot(gs[0], **ax_res_kws)
    ax_fit = fig.add_subplot(gs[1], sharex=ax_res, **ax_fit_kws)

    self.plot_fit(
        ax=ax_fit,
        datafmt=datafmt,
        fitfmt=fitfmt,
        yerr=yerr,
        initfmt=initfmt,
        xlabel=xlabel,
        ylabel=ylabel,
        numpoints=numpoints,
        data_kws=data_kws,
        fit_kws=fit_kws,
        init_kws=init_kws,
        ax_kws=ax_fit_kws,
        show_init=show_init,
        parse_complex=parse_complex,
    )
    self.plot_residuals(
        ax=ax_res,
        datafmt=datafmt,
        yerr=yerr,
        data_kws=data_kws,
        fit_kws=fit_kws,
        ax_kws=ax_res_kws,
        parse_complex=parse_complex,
    )
    plt.setp(ax_res.get_xticklabels(), visible=False)
    ax_fit.set_title("")
    if title is not None:
        ax_res.set_title(title)
    return fig, ax_res, ax_fit


def plot_components(
    self,
    ax=None,
    show_combined=True,
    alpha=1,
    log=False,
    keep_ylim=True,
    zorder=-10,
):
    from matplotlib import pyplot as plt

    ylim = None

    # if you are passing in an axis and wish to keep the current view limits:
    if (ax is not None) and (keep_ylim is True):
        ylim = ax.get_ylim()

    x = self.userkws["x"]
    if ax is None:
        ax = plt.gca()
    for p in self.eval_components().values():
        if log:
            p = np.log10(p)
        try:
            ax.plot(x, p, zorder=-10, alpha=alpha)
        except ValueError:
            ax.axhline(p, zorder=-10, alpha=alpha)
    if show_combined:
        ax.plot(x, self.best_fit, "k", zorder=zorder, alpha=alpha)

    if ylim is not None:
        ax.set_ylim(ylim)
    return ax


def stderrsdict(self):
    """Return an ordered dictionary of parameter stderrs.

    Returns
    -------
    dict
        A dictionary of :attr:`name`::attr:`stderr` pairs for each
        Parameter.
    """
    return {p.name: p.stderr for p in self.values()}


def valerrsdict(self):
    """Return a dictionary of parameter [value, stderr].

    Returns
    -------
    dict
        A dictionary of :attr:`name`:[:attr:`value`, :attr:`stderr`] pairs for each
        Parameter.
    """
    result = {}
    for p in self.values():
        result[p.name] = p.value
        result[p.name + "_err"] = p.stderr
    return result


def set_param_hints_endswith(self, name, **kwargs):
    """Set param hints for all model params names ending in `name`.

    Parameters
    ----------
    name : str
        The string to search the param names for, at the end of the name.
    **kwargs : dict
        Passed to :meth:`lmfit.models.Model.set_param_hint` for each matching
        param name.

    See Also
    --------
    :meth:`lmfit.models.Model.set_param_hint`

    Examples
    --------
    >>> from threadcount.models import Const_3GaussModel
    >>> model = Const_3GaussModel()
    >>> model.set_param_hint_endswith("_sigma", min=0.9)
    """
    names = self.param_names
    for this_name in names:
        if this_name.endswith(name):
            merged = dict(kwargs)
            existing = self.param_hints.get(this_name, {})
            if "min" in merged and "min" in existing:
                merged["min"] = max(merged["min"], existing["min"])
            if "max" in merged and "max" in existing:
                merged["max"] = min(merged["max"], existing["max"])
            self.set_param_hint(this_name, **merged)


def mc_iter(self, n_mc_iterations=0, distribution="normal"):
    """ModelResult extension to change the data related to sigma and refit.

    The new data will be randomly `n_mc_iterations` times, using the data
    value and the sigma as inputs to the random number generator.

    `distribution` options may be:

    * "normal", which returns a normal distribution
      where mean = data value and sigma = sigma.
    * "uniform", which returns a uniform distribution in the range
      [data - 2*sigma, data + 2*sigma)

    The original ModelResult will be returned as the 0th element, meaning
    an array of 1+`n_mc_iterations` will be returned.

    Parameters
    ----------
    n_mc_iterations : int, optional
        The number of new data sets to generate and fit, by default 0
    distribution : "normal" or "uniform", optional
        The type of random distribution to use, by default "normal"

    Returns
    -------
    list of ModelResult
        a list of 1+`n_mc_iterations` ModelResults, where the first element
        contains the original ModelResult (i.e. the real measured data.)

    Raises
    ------
    NotImplementedError
        If `distribution` is not recognized, this function cannot complete.
    """  # noqa: D403
    if n_mc_iterations == 0:
        return [self]

    # extract fit input from self
    data = self.data
    sigma = 1 / self.weights
    params = self.init_params
    # print(params)

    if distribution == "normal":
        distribution_fcn = np.random.default_rng(42).normal
        input1 = data  # loc ("center")
        input2 = sigma  # scale ("standard deviation")
    elif distribution == "uniform":
        distribution_fcn = np.random.default_rng(42).uniform
        input1 = data - 2 * sigma  # low
        input2 = data + 2 * sigma  # high
    else:
        raise NotImplementedError("distribution " + distribution + " not implemented.")
    # use the above definitions to calculate the monte carlo iterations.
    mc_data = distribution_fcn(
        input1, input2, (n_mc_iterations, np.broadcast(input1, input2).size)
    )
    mc_fits = [self]
    for mcd in mc_data:
        modelresult = copy(self)
        modelresult.params = params.copy()
        modelresult.fit(data=mcd)  # , params=params)
        mc_fits += [modelresult]
    return mc_fits


def summary_array(self, fit_info=None, param_info=None):
    if fit_info is None:
        fit_info = []
    if param_info is None:
        param_info = []

    result = [getattr(self, attr) for attr in fit_info]
    d = self.params.valerrsdict()
    result += [d.get(par, None) for par in param_info]

    return np.array(result, dtype=float)


def order_gauss(self, delta_x=0.5):
    # shifting things around can get messy when there are expressions involved.
    # First things first: Lets remove all expressions.
    for p in self.values():
        p.set(expr="")

    ngauss = sum([x.startswith("g") and x.endswith("_sigma") for x in self])
    if ngauss in (0, 1):
        return

    centers = [self.get("g{}_center".format(i + 1)).value for i in range(ngauss)]
    heights = [self.get("g{}_height".format(i + 1)).value for i in range(ngauss)]

    order = np.argsort(centers)
    centers = np.array(centers)[order]
    heights = np.array(heights)[order]

    for i in range(ngauss - 1):
        if centers[i + 1] - centers[i] < delta_x:
            # now we have to compare heights, and set the tallest one second
            if heights[i + 1] < heights[i]:
                # print("order changed from heights")
                heights[i], heights[i + 1] = heights[i + 1], heights[i]
                centers[i], centers[i + 1] = centers[i + 1], centers[i]
                order[i], order[i + 1] = order[i + 1], order[i]
    new_order = list(order)
    paramcopy = self.copy()
    for i, order in enumerate(new_order):
        if i != order:
            # print("reording g{},g{}".format(i + 1, order + 1))
            dest_prefix = "g{}_".format(i + 1)
            orig_prefix = "g{}_".format(order + 1)
            # g{order+1}_ -> g{i+1}_
            for name in self.keys():
                if name.startswith(dest_prefix):
                    suffix = name[len(dest_prefix) :]
                    self[name] = paramcopy[orig_prefix + suffix]


def aic_real(self):
    """Chisqr + 2 * nvarys."""
    try:
        _neg2_log_likel = self.chisqr
        nvarys = getattr(self, "nvarys", len(self.init_vals))
        return _neg2_log_likel + 2 * nvarys
    except (AttributeError, TypeError):
        return None


def bic_real(self):
    """Chisqr + np.log(ndata) * nvarys."""
    try:
        _neg2_log_likel = self.chisqr
        # fallback incase nvarys or ndata not defined.
        nvarys = getattr(self, "nvarys", len(self.init_vals))
        ndata = getattr(self, "ndata", len(self.residual))
        return _neg2_log_likel + np.log(ndata) * nvarys
    except (AttributeError, TypeError):
        return None


def _minimizer_check_fast_params(self):
    """Check that the fit can use the fast methods (no restriction here)."""


def _modelresult_check_fast_params(self):
    """Require every model function argument to be a varying parameter.

    ``Model.eval_fast`` calls ``func(x, *values)`` with the varying values
    only, so a fixed (or expression-constrained) function argument would shift
    all following arguments. Raise instead of silently fitting the wrong model.
    """
    model = self.model
    arg_names = [model._prefix + n for n in model._param_root_names]
    var_names = list(self.result.var_names)
    if arg_names != var_names:
        fixed = [n for n in arg_names if n not in var_names]
        extra = [n for n in var_names if n not in arg_names]
        raise ValueError(
            "Fast fitting methods require every model function argument to be "
            "a varying parameter, in function order. Not varying: "
            f"{fixed}; varying but not a function argument: {extra}. "
            "Use a standard method (e.g. 'leastsq' or 'nelder') instead."
        )


def _model_eval_fast(self, nvars, **kwargs):
    """Evaluate the model function directly from the list of varying values.

    This skips the `Parameters` machinery and is only called by the fast
    fitting methods (``fast_leastsq`` and ``fast_nelder``). `nvars` holds the
    value of every function argument that follows the independent variable
    ``x``, in function order.
    """
    return self.func(kwargs["x"], *nvars)


def _model_residual_fast(self, nvars, data, weights, nfev, **kwargs):
    """Return the residual for the ``fast_leastsq`` and ``fast_nelder`` methods.

    Like :meth:`lmfit.Model._residual` but evaluates the model with
    :meth:`eval_fast`, and checks for NaN only on the first iterations. The
    sign convention is ``(data - model) * weights``, as in lmfit.
    """
    model = self.eval_fast(nvars, **kwargs)

    # check for NaN at the first iteration
    if nfev < 2:
        if self.nan_policy == "raise" and not np.all(np.isfinite(model)):
            msg = (
                "The model function generated NaN values and the fit "
                "aborted! Please check your model function and/or set "
                "boundaries on parameters where applicable. In cases like "
                "this, using \"nan_policy='omit'\" will probably not work."
            )
            raise ValueError(msg)

    diff = data - model

    if diff.dtype == complex:
        # data/model are complex
        diff = diff.ravel().view(float)
        if weights is not None:
            if weights.dtype == complex:
                # weights are complex
                weights = weights.ravel().view(float)
            else:
                # real weights but complex data
                weights = (weights + 1j * weights).ravel().view(float)
    if weights is not None:
        diff *= weights
    return np.asarray(diff).ravel()  # for compatibility with pandas.Series


def _minimizer_residual_fast(self, fvars, apply_bounds_transformation=True):
    """Residual function for the fast fitting methods.

    Adapted from ``Minimizer.__residual``. The parameter values are passed to
    the user function as a plain list; the `Parameters` object is neither
    updated nor evaluated for constraints. The nan policy is applied only on
    the first iteration.
    """
    params = self.result.params

    if fvars.shape == ():
        fvars = fvars.reshape((1,))

    if apply_bounds_transformation:
        _par_list = [
            params[name].from_internal(val)
            for name, val in zip(self.result.var_names, fvars)
        ]
    else:
        _par_list = list(fvars)

    if self.max_nfev is None:
        self.max_nfev = 200000 * (len(fvars) + 1)

    self.result.nfev += 1
    nfev = self.result.nfev
    self.result.last_internal_values = fvars
    if self.result.nfev > self.max_nfev:
        self.result.aborted = True
        m = f"number of function evaluations > {self.max_nfev}"
        self.result.message = f"Fit aborted: {m}"
        self.result.success = False
        raise _lmfit_minimizer.AbortFitException(
            f"fit aborted: too many function evaluations {self.max_nfev}"
        )

    out = self.userfcn(_par_list, *self.userargs, nfev, **self.userkws)

    if callable(self.iter_cb):
        abort = self.iter_cb(
            params, self.result.nfev, out, *self.userargs, **self.userkws
        )
        self._abort = self._abort or abort

    if self._abort:
        self.result.residual = out
        self.result.aborted = True
        self.result.message = (
            "Fit aborted by user callback. Could not estimate error-bars."
        )
        self.result.success = False
        raise _lmfit_minimizer.AbortFitException("fit aborted by user.")

    # check nan at the first iteration
    if nfev < 2:
        out = _lmfit_minimizer.coerce_float64(
            np.asarray(out).ravel(), nan_policy=self.nan_policy
        )
    return out


def _minimizer_penalty_fast(self, fvars):
    """Fast version of :meth:`lmfit.Minimizer.penalty`."""
    if self.result.method in ["brute", "shgo", "dual_annealing"]:
        apply_bounds_transformation = False
    else:
        apply_bounds_transformation = True

    r = self._minimizer_residual_fast(fvars, apply_bounds_transformation)
    if isinstance(r, np.ndarray) and r.size > 1:
        r = self.reduce_fcn(r)
        if isinstance(r, np.ndarray) and r.size > 1:
            r = r.sum()
    return r


def _minimizer_calculate_covariance_matrix_fast(self, fvars):
    """Fast version of :meth:`lmfit.Minimizer._calculate_covariance_matrix`."""
    warnings.filterwarnings(action="ignore", module="scipy", message="^internal gelsd")

    nfev = deepcopy(self.result.nfev)
    best_vals = self.result.params.valuesdict()

    try:
        Hfun = _lmfit_minimizer.ndt.Hessian(self.penalty_fast, step=1.0e-4)
        hessian_ndt = Hfun(fvars)
        cov_x = inv(hessian_ndt) * 2.0

        if cov_x.diagonal().min() < 0:
            # we know the calculated covariance is incorrect, so we set the covariance to None
            cov_x = None
    except (LinAlgError, ValueError):
        cov_x = None
    finally:
        self.result.nfev = nfev

    # restore original values
    for name in self.result.var_names:
        self.result.params[name].value = float(best_vals[name])
    return cov_x


def _minimizer_leastsq_fast(self, params=None, max_nfev=None, **kws):
    """Levenberg-Marquardt fit using the fast residual (``fast_leastsq``).

    Adapted from :meth:`lmfit.Minimizer.leastsq`, with the same default
    ``scipy.optimize.leastsq`` options.
    """
    result = self.prepare_fit(params=params)
    self._check_fast_params()
    result.method = "fast_leastsq"
    result.nfev -= 2  # correct for "pre-fit" initialization/checks
    variables = result._init_vals_internal

    # note we set the max number of function evaluations here, and send twice that
    # value to the solver so it essentially never stops on its own
    self.set_max_nfev(max_nfev, 2000 * (result.nvarys + 1))

    lskws = dict(
        Dfun=None,
        full_output=1,
        col_deriv=0,
        ftol=1.5e-8,
        xtol=1.5e-8,
        gtol=0.0,
        maxfev=2 * self.max_nfev,
        epsfcn=1.0e-10,
        factor=100,
        diag=None,
    )
    if "maxfev" in kws:
        warnings.warn(
            _lmfit_minimizer.maxeval_warning.format(
                "maxfev", _lmfit_minimizer.thisfuncname()
            ),
            RuntimeWarning,
            stacklevel=2,
        )
        kws.pop("maxfev")

    lskws.update(self.kws)
    lskws.update(kws)
    self.col_deriv = False
    if lskws["Dfun"] is not None:
        self.jacfcn = lskws["Dfun"]
        self.col_deriv = lskws["col_deriv"]
        lskws["Dfun"] = self._jacobian

    # suppress runtime warnings during fit and error analysis
    orig_warn_settings = np.geterr()
    np.seterr(all="ignore")
    result.call_kws = lskws

    try:
        lsout = _scipy_leastsq(self._minimizer_residual_fast, variables, **lskws)
    except _lmfit_minimizer.AbortFitException:
        pass

    if not result.aborted:
        _best, _cov, _infodict, errmsg, ier = lsout
    else:
        _best = result.last_internal_values
        _cov = None
        ier = -1
        errmsg = "Fit aborted."

    # update parameters
    for name, val in zip(result.var_names, _best):
        result.params[name].value = result.params[name].from_internal(val)
    result.params.update_constraints()

    result.nfev -= 1
    if result.nfev >= self.max_nfev:
        result.nfev = self.max_nfev - 1
    self.result.nfev = result.nfev
    try:
        result.residual = self._minimizer_residual_fast(_best)
        result._calculate_statistics()
    except _lmfit_minimizer.AbortFitException:
        pass

    result.ier = ier
    result.lmdif_message = errmsg
    result.success = ier in [1, 2, 3, 4]
    if ier in {1, 2, 3}:
        result.message = "Fit succeeded."
    elif ier == 0:
        result.message = (
            "Invalid Input Parameters. I.e. more variables "
            "than data points given, tolerance < 0.0, or "
            "no data provided."
        )
    elif ier == 4:
        result.message = "One or more variable did not affect the fit."
    elif ier == 5:
        result.message = self._err_max_evals.format(lskws["maxfev"])
    else:
        result.message = "Tolerance seems to be too small."

    # self.errorbars = error bars were successfully estimated
    result.errorbars = _cov is not None
    if result.errorbars:
        # transform the covariance matrix to "external" parameter space
        result.covar = self._int2ext_cov_x(_cov, _best)
        # calculate parameter uncertainties and correlations
        self._calculate_uncertainties_correlations()
    else:
        result.message = f"{result.message} Could not estimate error-bars."

    np.seterr(**orig_warn_settings)

    return result


def _minimizer_nelder_fast(self, params=None, max_nfev=None, **kws):
    """Nelder-Mead fit using the fast residual (``fast_nelder``)."""
    result = self.prepare_fit(params=params)
    self._check_fast_params()
    result.method = "fast_nelder"
    result.scipy_method = "Nelder-Mead"
    variables = result._init_vals_internal
    self.set_max_nfev(max_nfev, 2000 * (result.nvarys + 1))

    fmin_kws = dict(method=result.scipy_method, options={"maxiter": 2 * self.max_nfev})
    fmin_kws.update(self.kws)

    if "maxiter" in kws:
        warnings.warn(
            _lmfit_minimizer.maxeval_warning.format(
                "maxiter", _lmfit_minimizer.thisfuncname()
            ),
            RuntimeWarning,
            stacklevel=2,
        )
        kws.pop("maxiter")
    fmin_kws.update(kws)

    result.call_kws = fmin_kws

    try:
        ret = _scipy_minimize(self.penalty_fast, variables, **fmin_kws)
    except _lmfit_minimizer.AbortFitException:
        pass

    if not result.aborted:
        if isinstance(ret, dict):
            for attr, value in ret.items():
                setattr(result, attr, value)
        else:
            for attr in dir(ret):
                if not attr.startswith("_"):
                    setattr(result, attr, getattr(ret, attr))

        result.x = np.atleast_1d(result.x)
        result.residual = self._minimizer_residual_fast(result.x)
        result.nfev -= 1
    else:
        result.x = result.last_internal_values
        self.result.nfev -= 2
        self._abort = False
        result.residual = self._minimizer_residual_fast(result.x)
        result.nfev += 1

    # update params after finishing fitting
    for name, val in zip(result.var_names, result.x):
        result.params[name].value = result.params[name].from_internal(val)
    result.params.update_constraints()

    result._calculate_statistics()

    # calculate the cov_x and estimate uncertainties/correlations
    self.result.uvars = None
    if (
        not result.aborted
        and self.calc_covar
        and _lmfit_minimizer.HAS_NUMDIFFTOOLS
        and len(result.residual) > len(result.var_names)
    ):
        _covar_ndt = self._calculate_covariance_matrix_fast(result.x)
        if _covar_ndt is not None:
            result.covar = self._int2ext_cov_x(_covar_ndt, result.x)
            self._calculate_uncertainties_correlations()

    return result


def _is_fast_method(method):
    method = method.lower()
    return method.startswith("fast_leasts") or method == "fast_nelder"


def _unpatched(func):
    """Return the original function if `func` is already one of our wrappers.

    Keeps the wrappers from stacking when this module is reloaded.
    """
    return getattr(func, "_threadcount_original", func)


_original_minimize = _unpatched(lmfit.minimizer.Minimizer.minimize)
_original_modelresult_init = _unpatched(lmfit.model.ModelResult.__init__)


def _minimize_with_fast_methods(self, method="leastsq", params=None, **kws):
    """Minimizer.minimize with the extra methods "fast_leastsq" and "fast_nelder".

    All other methods are handled by the original :meth:`lmfit.Minimizer.minimize`.
    """
    if not _is_fast_method(method):
        return _original_minimize(self, method=method, params=params, **kws)

    kwargs = {"params": params}
    kwargs.update(self.kws)
    for maxnfev_alias in ("maxfev", "maxiter"):
        if maxnfev_alias in kws:
            warnings.warn(
                _lmfit_minimizer.maxeval_warning.format(
                    maxnfev_alias, _lmfit_minimizer.thisfuncname()
                ),
                RuntimeWarning,
                stacklevel=2,
            )
            kws.pop(maxnfev_alias)
    kwargs.update(kws)

    if method.lower().startswith("fast_leasts"):
        return self.leastsq_fast(**kwargs)
    return self.nelder_fast(**kwargs)


def _modelresult_init(self, model, params, *args, **kwargs):
    """ModelResult.__init__ that uses the fast residual for fast methods."""
    method = kwargs.get("method", args[2] if len(args) > 2 else "leastsq")
    fast = _is_fast_method(method)
    if fast and isinstance(model, lmfit.CompositeModel):
        raise NotImplementedError(
            "Fast fitting methods are not available for CompositeModel. "
            "Use normal methods instead."
        )
    _original_modelresult_init(self, model, params, *args, **kwargs)
    if fast:
        self.userfcn = model._residual_fast


def extend_lmfit(lmfit):
    print("function extend_lmfit has been run")

    lmfit.minimizer.MinimizerResult.aic_real = property(aic_real)
    lmfit.minimizer.MinimizerResult.bic_real = property(bic_real)
    # lmfit.model.ModelResult.aic_real = property(aic)
    # lmfit.model.ModelResult.bic_real = property(bic)

    lmfit.model.ModelResult.plot2 = plot2
    lmfit.model.ModelResult.plot_components = plot_components
    lmfit.model.ModelResult.mc_iter = mc_iter
    lmfit.model.ModelResult.summary_array = summary_array

    lmfit.model.Model.set_param_hint_endswith = set_param_hints_endswith

    lmfit.parameter.Parameters.stderrsdict = stderrsdict
    lmfit.parameter.Parameters.valerrsdict = valerrsdict
    lmfit.parameter.Parameters.order_gauss = order_gauss

    lmfit.parameter.Parameter.setup_bounds = _numba_setup_bounds

    # fast fitting methods ("fast_leastsq", "fast_nelder")
    _minimize_with_fast_methods._threadcount_original = _original_minimize
    _modelresult_init._threadcount_original = _original_modelresult_init
    lmfit.minimizer.Minimizer.minimize = _minimize_with_fast_methods
    lmfit.model.ModelResult.__init__ = _modelresult_init
    lmfit.minimizer.Minimizer._minimizer_residual_fast = _minimizer_residual_fast
    lmfit.minimizer.Minimizer.penalty_fast = _minimizer_penalty_fast
    lmfit.minimizer.Minimizer._calculate_covariance_matrix_fast = (
        _minimizer_calculate_covariance_matrix_fast
    )
    lmfit.minimizer.Minimizer.leastsq_fast = _minimizer_leastsq_fast
    lmfit.minimizer.Minimizer.nelder_fast = _minimizer_nelder_fast
    lmfit.model.Model.eval_fast = _model_eval_fast
    lmfit.minimizer.Minimizer._check_fast_params = _minimizer_check_fast_params
    lmfit.model.ModelResult._check_fast_params = _modelresult_check_fast_params
    lmfit.model.Model._residual_fast = _model_residual_fast


# Save the original lmfit setup_bounds *before* extend_lmfit replaces it so
# that tests can compare our patch against the real lmfit on identical inputs.
_original_setup_bounds = lmfit.parameter.Parameter.setup_bounds

extend_lmfit(lmfit)
