/// @file optim.hpp
/// @defgroup group_optim Nonlinear Optimization and Root Finding
/// @brief Scalar root finding (`fzero`), bounded 1-D minimization (`fminbnd`), Nelder-Mead simplex search (`fminsearch`), and option builders.
#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/value/fn_handle.hpp>
#include <numkit/value/value.hpp>

#ifndef NUMKIT_OPTIM_API
#  if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(NUMKIT_OPTIM_EXPORTS)
#      define NUMKIT_OPTIM_API __declspec(dllexport)
#    elif defined(NUMKIT_OPTIM_STATIC)
#      define NUMKIT_OPTIM_API
#    else
#      define NUMKIT_OPTIM_API __declspec(dllimport)
#    endif
#  else
#    if defined(__GNUC__) && __GNUC__ >= 4
#      define NUMKIT_OPTIM_API __attribute__((visibility("default")))
#    else
#      define NUMKIT_OPTIM_API
#    endif
#  endif
#endif

namespace numkit {
class PluginContext;
} // namespace numkit

namespace numkit::optim {

/// @addtogroup group_optim
/// @{

/// @brief Register the optimization solver and options builtins into the bare namespace.
/// @param ctx  Target plugin context receiving the global optimization entries.
NUMKIT_OPTIM_API void install(PluginContext &ctx);

// ── Options management ───────────────────────────────────────────────────────

/// @brief Create or update an optimization options structure.
/// @param args  Zero or more leading option structs followed by field name-value pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Populated optimization options struct.
/// @throws numkit::Error  `numkit:optimset:badArg` when an option key is not text.
[[nodiscard]] NUMKIT_OPTIM_API Value optimset(keel::ArrayRef<Value> args = {}, keel::Allocator *mr = nullptr);

/// @brief Query a field from an optimization options structure with fallback default.
/// @param opts       Options struct from @ref optimset, or empty `[]`.
/// @param name       Field name text scalar.
/// @param default_v  Fallback value returned when \p opts lacks a non-empty \p name field.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Field value or \p default_v.
[[nodiscard]] NUMKIT_OPTIM_API Value optimget(const Value &opts, const Value &name, const Value &default_v = Value(), keel::Allocator *mr = nullptr);

/// @brief Create solver-specific optimization options structure (`SolverName` + key-value pairs).
/// @param solver  Solver name string/char scalar.
/// @param opts    Trailing option name-value pairs.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Struct with `SolverName` and configured option fields.
[[nodiscard]] NUMKIT_OPTIM_API Value optimoptions(const Value &solver, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

// ── Root finding & derivative-free minimization ──────────────────────────────

/// @brief Find a scalar root of \f$ f(x) = 0 \f$ via Brent-Dekker root finding (C++ callback).
/// @param fn    Objective callback evaluating scalar `f(x)` into `outs[0]`.
/// @param x0    Finite scalar initial guess (auto-bracketed) or 2-element bracketing interval `[a, b]`.
/// @param opts  Optional options struct (`TolX`) or scalar tolerance.
/// @param outs  Output slice `[x]`, `[x, fval]`, `[x, fval, exitflag]`, or `[x, fval, exitflag, output]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @throws numkit::Error  On non-finite/invalid `x0` (`numkit:fzero:badX0`, `numkit:fzero:badInterval`) or bracketing/convergence failure.
NUMKIT_OPTIM_API void fzero(FnHandle fn, const Value &x0, const Value &opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Find a scalar root via Brent-Dekker root finding (plugin handle dispatch with trailing parameters).
/// @param fn     Callable runtime function handle value evaluated through \p ctx.
/// @param x0     Finite scalar initial guess or 2-element bracketing interval `[a, b]`.
/// @param opts   Options struct from @ref optimset, tolerance scalar, or empty `Value()`.
/// @param extra  Additional user parameters appended to each call `fn(x, extra...)`.
/// @param ctx    Active plugin context used to evaluate \p fn.
/// @param outs   Output slice `[x, fval, exitflag, output]`.
/// @param mr     Memory resource for output allocation (`nullptr` for context/default allocator).
NUMKIT_OPTIM_API void fzero(const Value &fn, const Value &x0, const Value &opts, keel::ArrayRef<Value> extra, PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Single-output @ref fzero returning root location `x`.
/// @param fn    Objective callback `f(x)`.
/// @param x0    Scalar initial guess or 2-element bracketing interval `[a, b]`.
/// @param opts  Optional solver options struct or tolerance.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Root location `x`.
[[nodiscard]] NUMKIT_OPTIM_API Value fzero(FnHandle fn, const Value &x0, const Value &opts = Value(), keel::Allocator *mr = nullptr);

/// @brief Typed multi-output @ref fzero returning `ValueOut<N>` (`[x, fval, exitflag, output]`).
/// @tparam N    Output arity in `[2, 4]`.
/// @param fn    Objective callback `f(x)`.
/// @param x0    Scalar initial guess or 2-element bracketing interval `[a, b]`.
/// @param opts  Optional solver options struct or tolerance.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Tuple supporting C++20 structured bindings.
template <keel::usize N>
requires (N >= 2u && N <= 4u)
[[nodiscard]] inline ValueOut<N> fzero(FnHandle fn, const Value &x0, const Value &opts = Value(), keel::Allocator *mr = nullptr)
{
    Value buf[N];
    fzero(fn, x0, opts, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Minimize a scalar function over \f$ [x_1, x_2] \f$ via Brent parabolic interpolation (C++ callback).
/// @param fn    Scalar objective callback `f(x)`.
/// @param x1    Finite lower interval endpoint (`x1 < x2`).
/// @param x2    Finite upper interval endpoint (`x1 < x2`).
/// @param opts  Optional options struct (`TolX`) or scalar tolerance (default `1e-6`).
/// @param outs  Output slice `[x, fval, exitflag, output]`.
/// @param mr    Memory resource (`nullptr` for default).
/// @throws numkit::Error  `numkit:fminbnd:badRange` or `numkit:fminbnd:failed`.
NUMKIT_OPTIM_API void fminbnd(FnHandle fn, const Value &x1, const Value &x2, const Value &opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Minimize a scalar function over `[x1, x2]` (plugin handle dispatch with trailing parameters).
/// @param fn     Callable runtime function handle value evaluated through \p ctx.
/// @param x1     Finite lower interval endpoint (`x1 < x2`).
/// @param x2     Finite upper interval endpoint (`x1 < x2`).
/// @param opts   Options struct (`TolX`), scalar tolerance, or empty `Value()`.
/// @param extra  Additional user parameters appended to each call `fn(x, extra...)`.
/// @param ctx    Active plugin context used to evaluate \p fn.
/// @param outs   Output slice `[x, fval, exitflag, output]`.
/// @param mr     Memory resource (`nullptr` for context/default allocator).
NUMKIT_OPTIM_API void fminbnd(const Value &fn, const Value &x1, const Value &x2, const Value &opts, keel::ArrayRef<Value> extra, PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Single-output @ref fminbnd returning minimizer `x`.
/// @param fn    Scalar objective callback `f(x)`.
/// @param x1    Finite lower bound.
/// @param x2    Finite upper bound.
/// @param opts  Optional solver options struct or tolerance.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Estimated minimizer `x`.
[[nodiscard]] NUMKIT_OPTIM_API Value fminbnd(FnHandle fn, const Value &x1, const Value &x2, const Value &opts = Value(), keel::Allocator *mr = nullptr);

/// @brief Typed multi-output @ref fminbnd returning `ValueOut<N>` (`[x, fval, exitflag, output]`).
/// @tparam N    Output arity in `[2, 4]`.
/// @param fn    Scalar objective callback `f(x)`.
/// @param x1    Finite lower bound.
/// @param x2    Finite upper bound.
/// @param opts  Optional solver options struct or tolerance.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Tuple supporting C++20 structured bindings.
template <keel::usize N>
requires (N >= 2u && N <= 4u)
[[nodiscard]] inline ValueOut<N> fminbnd(FnHandle fn, const Value &x1, const Value &x2, const Value &opts = Value(), keel::Allocator *mr = nullptr)
{
    Value buf[N];
    fminbnd(fn, x1, x2, opts, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Minimize an unconstrained multivariate objective via Nelder-Mead simplex search (C++ callback).
/// @param fn    Multivariate scalar objective callback `f(x)`.
/// @param x0    Non-empty initial point vector/matrix; output `x` matches `x0` row/column shape.
/// @param opts  Optional options struct (`TolX`) or scalar tolerance (default `1e-4`).
/// @param outs  Output slice `[x, fval, exitflag, output]`.
/// @param mr    Memory resource (`nullptr` for default).
/// @throws numkit::Error  `numkit:fminsearch:badX0` or `numkit:fminsearch:failed`.
NUMKIT_OPTIM_API void fminsearch(FnHandle fn, const Value &x0, const Value &opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Minimize an unconstrained objective via Nelder-Mead (plugin handle dispatch with trailing parameters).
/// @param fn     Callable runtime function handle value evaluated through \p ctx.
/// @param x0     Non-empty initial point vector/matrix.
/// @param opts   Options struct (`TolX`), scalar tolerance, or empty `Value()`.
/// @param extra  Additional user parameters appended to each call `fn(x, extra...)`.
/// @param ctx    Active plugin context used to evaluate \p fn.
/// @param outs   Output slice `[x, fval, exitflag, output]`.
/// @param mr     Memory resource (`nullptr` for context/default allocator).
NUMKIT_OPTIM_API void fminsearch(const Value &fn, const Value &x0, const Value &opts, keel::ArrayRef<Value> extra, PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Single-output @ref fminsearch returning minimizer `x`.
/// @param fn    Multivariate objective callback `f(x)`.
/// @param x0    Initial point vector/matrix.
/// @param opts  Optional solver options struct or tolerance.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Minimizer point with same row/column orientation as \p x0.
[[nodiscard]] NUMKIT_OPTIM_API Value fminsearch(FnHandle fn, const Value &x0, const Value &opts = Value(), keel::Allocator *mr = nullptr);

/// @brief Typed multi-output @ref fminsearch returning `ValueOut<N>` (`[x, fval, exitflag, output]`).
/// @tparam N    Output arity in `[2, 4]`.
/// @param fn    Multivariate objective callback `f(x)`.
/// @param x0    Initial point vector/matrix.
/// @param opts  Optional solver options struct or tolerance.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Tuple supporting C++20 structured bindings.
template <keel::usize N>
requires (N >= 2u && N <= 4u)
[[nodiscard]] inline ValueOut<N> fminsearch(FnHandle fn, const Value &x0, const Value &opts = Value(), keel::Allocator *mr = nullptr)
{
    Value buf[N];
    fminsearch(fn, x0, opts, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Unconstrained gradient minimization via BFGS quasi-Newton (`[x, fval, exitflag, output] = fminunc(...)`).
/// @param fn     Callable runtime function handle evaluating scalar `f(x)` through \p ctx.
/// @param x0     Non-empty initial point vector/matrix.
/// @param opts   Optional trailing options or user arguments passed to \p fn.
/// @param ctx    Active plugin context used to evaluate \p fn.
/// @param outs   Output slice `[x, fval, exitflag, output]`.
/// @param mr     Memory resource (`nullptr` for context/default).
NUMKIT_OPTIM_API void fminunc(const Value &fn, const Value &x0, keel::ArrayRef<Value> opts,
                              PluginContext *ctx, keel::MutArrayRef<Value> outs,
                              keel::Allocator *mr = nullptr);

/// @brief Single-output @ref fminunc returning minimizer `x`.
/// @param fn    Callable runtime function handle evaluated through \p ctx.
/// @param x0    Non-empty initial point vector/matrix.
/// @param opts  Optional trailing arguments.
/// @param ctx   Active plugin context.
/// @param mr    Memory resource (`nullptr` for context/default).
/// @return      Minimizer `x` matching \p x0 shape.
[[nodiscard]] inline Value fminunc(const Value &fn, const Value &x0,
                                   keel::ArrayRef<Value> opts = {},
                                   PluginContext *ctx = nullptr,
                                   keel::Allocator *mr = nullptr)
{
    Value out;
    fminunc(fn, x0, opts, ctx, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

/// @brief Typed multi-output @ref fminunc returning `ValueOut<N>`.
/// @tparam N    Output arity in `[2, 4]`.
/// @param fn    Callable runtime function handle evaluated through \p ctx.
/// @param x0    Non-empty initial point vector/matrix.
/// @param opts  Optional trailing arguments.
/// @param ctx   Active plugin context.
/// @param mr    Memory resource (`nullptr` for context/default).
/// @return      Structured-binding tuple `[x, fval, exitflag, output]`.
template <keel::usize N>
requires (N >= 2u && N <= 4u)
[[nodiscard]] inline ValueOut<N> fminunc(const Value &fn, const Value &x0,
                                         keel::ArrayRef<Value> opts = {},
                                         PluginContext *ctx = nullptr,
                                         keel::Allocator *mr = nullptr)
{
    Value buf[N];
    fminunc(fn, x0, opts, ctx, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Solve a system of nonlinear equations `F(x) = 0` via Levenberg-Marquardt.
/// @param fn     Callable runtime function handle returning `F(x)` through \p ctx.
/// @param x0     Non-empty initial guess vector/matrix.
/// @param opts   Optional trailing options or parameters.
/// @param ctx    Active plugin context used to evaluate \p fn.
/// @param outs   Output slice `[x, fval, exitflag]`.
/// @param mr     Memory resource (`nullptr` for context/default).
NUMKIT_OPTIM_API void fsolve(const Value &fn, const Value &x0, keel::ArrayRef<Value> opts,
                             PluginContext *ctx, keel::MutArrayRef<Value> outs,
                             keel::Allocator *mr = nullptr);

/// @brief Single-output @ref fsolve returning root `x`.
/// @param fn    Callable runtime function handle evaluated through \p ctx.
/// @param x0    Non-empty initial guess.
/// @param opts  Optional trailing arguments.
/// @param ctx   Active plugin context.
/// @param mr    Memory resource (`nullptr` for context/default).
/// @return      Root `x` matching \p x0 shape.
[[nodiscard]] inline Value fsolve(const Value &fn, const Value &x0,
                                  keel::ArrayRef<Value> opts = {},
                                  PluginContext *ctx = nullptr,
                                  keel::Allocator *mr = nullptr)
{
    Value out;
    fsolve(fn, x0, opts, ctx, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

/// @brief Typed multi-output @ref fsolve returning `ValueOut<N>`.
/// @tparam N    Output arity in `[2, 3]`.
/// @param fn    Callable runtime function handle evaluated through \p ctx.
/// @param x0    Non-empty initial guess.
/// @param opts  Optional trailing arguments.
/// @param ctx   Active plugin context.
/// @param mr    Memory resource (`nullptr` for context/default).
/// @return      Structured-binding tuple `[x, fval, exitflag]`.
template <keel::usize N>
requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> fsolve(const Value &fn, const Value &x0,
                                        keel::ArrayRef<Value> opts = {},
                                        PluginContext *ctx = nullptr,
                                        keel::Allocator *mr = nullptr)
{
    Value buf[N];
    fsolve(fn, x0, opts, ctx, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Solve nonlinear least squares `min ||F(x)||_2^2` (`[p, resnorm, residual, exitflag] = lsqnonlin(...)`).
/// @param fn     Callable residual handle `F(p)` evaluated through \p ctx.
/// @param p0     Non-empty initial parameter vector/matrix.
/// @param opts   Optional trailing `[lb, ub, options]`.
/// @param ctx    Active plugin context used to evaluate \p fn.
/// @param outs   Output slice `[p, resnorm, residual, exitflag]`.
/// @param mr     Memory resource (`nullptr` for context/default).
NUMKIT_OPTIM_API void lsqnonlin(const Value &fn, const Value &p0, keel::ArrayRef<Value> opts,
                                PluginContext *ctx, keel::MutArrayRef<Value> outs,
                                keel::Allocator *mr = nullptr);

/// @brief Single-output @ref lsqnonlin returning parameter vector `p`.
/// @param fn    Callable residual handle evaluated through \p ctx.
/// @param p0    Non-empty initial parameter guess.
/// @param opts  Optional `[lb, ub, options]`.
/// @param ctx   Active plugin context.
/// @param mr    Memory resource (`nullptr` for context/default).
/// @return      Fitted parameters `p`.
[[nodiscard]] inline Value lsqnonlin(const Value &fn, const Value &p0,
                                     keel::ArrayRef<Value> opts = {},
                                     PluginContext *ctx = nullptr,
                                     keel::Allocator *mr = nullptr)
{
    Value out;
    lsqnonlin(fn, p0, opts, ctx, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

/// @brief Typed multi-output @ref lsqnonlin returning `ValueOut<N>`.
/// @tparam N    Output arity in `[2, 4]`.
/// @param fn    Callable residual handle evaluated through \p ctx.
/// @param p0    Non-empty initial parameter guess.
/// @param opts  Optional `[lb, ub, options]`.
/// @param ctx   Active plugin context.
/// @param mr    Memory resource (`nullptr` for context/default).
/// @return      Structured-binding tuple `[p, resnorm, residual, exitflag]`.
template <keel::usize N>
requires (N >= 2u && N <= 4u)
[[nodiscard]] inline ValueOut<N> lsqnonlin(const Value &fn, const Value &p0,
                                           keel::ArrayRef<Value> opts = {},
                                           PluginContext *ctx = nullptr,
                                           keel::Allocator *mr = nullptr)
{
    Value buf[N];
    lsqnonlin(fn, p0, opts, ctx, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Solve nonlinear curve fitting `min ||F(p, xdata) - ydata||_2^2`.
/// @param fn     Callable model handle `F(p, xdata)` evaluated through \p ctx.
/// @param p0     Non-empty initial parameter vector/matrix.
/// @param xdata  Input predictor array passed as 2nd argument to \p fn.
/// @param ydata  Target response array.
/// @param opts   Optional `[lb, ub, options]`.
/// @param ctx    Active plugin context used to evaluate \p fn.
/// @param outs   Output slice `[p, resnorm, residual, exitflag]`.
/// @param mr     Memory resource (`nullptr` for context/default).
NUMKIT_OPTIM_API void lsqcurvefit(const Value &fn, const Value &p0, const Value &xdata,
                                  const Value &ydata, keel::ArrayRef<Value> opts,
                                  PluginContext *ctx, keel::MutArrayRef<Value> outs,
                                  keel::Allocator *mr = nullptr);

/// @brief Single-output @ref lsqcurvefit returning fitted parameters `p`.
/// @param fn     Callable model handle evaluated through \p ctx.
/// @param p0     Non-empty initial parameter guess.
/// @param xdata  Input predictor array.
/// @param ydata  Target response array.
/// @param opts   Optional `[lb, ub, options]`.
/// @param ctx    Active plugin context.
/// @param mr     Memory resource (`nullptr` for context/default).
/// @return       Fitted parameters `p`.
[[nodiscard]] inline Value lsqcurvefit(const Value &fn, const Value &p0, const Value &xdata,
                                       const Value &ydata, keel::ArrayRef<Value> opts = {},
                                       PluginContext *ctx = nullptr,
                                       keel::Allocator *mr = nullptr)
{
    Value out;
    lsqcurvefit(fn, p0, xdata, ydata, opts, ctx, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

/// @brief Typed multi-output @ref lsqcurvefit returning `ValueOut<N>`.
/// @tparam N     Output arity in `[2, 4]`.
/// @param fn     Callable model handle evaluated through \p ctx.
/// @param p0     Non-empty initial parameter guess.
/// @param xdata  Input predictor array.
/// @param ydata  Target response array.
/// @param opts   Optional `[lb, ub, options]`.
/// @param ctx    Active plugin context.
/// @param mr     Memory resource (`nullptr` for context/default).
/// @return       Structured-binding tuple `[p, resnorm, residual, exitflag]`.
template <keel::usize N>
requires (N >= 2u && N <= 4u)
[[nodiscard]] inline ValueOut<N> lsqcurvefit(const Value &fn, const Value &p0, const Value &xdata,
                                             const Value &ydata, keel::ArrayRef<Value> opts = {},
                                             PluginContext *ctx = nullptr,
                                             keel::Allocator *mr = nullptr)
{
    Value buf[N];
    lsqcurvefit(fn, p0, xdata, ydata, opts, ctx, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Strictly-convex quadratic programming (`[x, fval, exitflag, output] = quadprog(H, f, ...)`).
/// @param H     Symmetric positive-definite quadratic matrix.
/// @param f     Linear objective vector.
/// @param opts  Optional `[A, b, Aeq, beq, lb, ub, x0, options]`.
/// @param outs  Output slice `[x, fval, exitflag, output]`.
/// @param mr    Memory resource (`nullptr` for default).
NUMKIT_OPTIM_API void quadprog(const Value &H, const Value &f, keel::ArrayRef<Value> opts,
                               keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Single-output @ref quadprog returning solution vector `x`.
/// @param H     Symmetric positive-definite matrix.
/// @param f     Linear objective vector.
/// @param opts  Optional `[A, b, Aeq, beq, lb, ub, x0, options]`.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Optimal solution column vector `x`.
[[nodiscard]] inline Value quadprog(const Value &H, const Value &f,
                                    keel::ArrayRef<Value> opts = {},
                                    keel::Allocator *mr = nullptr)
{
    Value out;
    quadprog(H, f, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

/// @brief Typed multi-output @ref quadprog returning `ValueOut<N>`.
/// @tparam N    Output arity in `[2, 4]`.
/// @param H     Symmetric positive-definite matrix.
/// @param f     Linear objective vector.
/// @param opts  Optional `[A, b, Aeq, beq, lb, ub, x0, options]`.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Structured-binding tuple `[x, fval, exitflag, output]`.
template <keel::usize N>
requires (N >= 2u && N <= 4u)
[[nodiscard]] inline ValueOut<N> quadprog(const Value &H, const Value &f,
                                          keel::ArrayRef<Value> opts = {},
                                          keel::Allocator *mr = nullptr)
{
    Value buf[N];
    quadprog(H, f, opts, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Linear programming (`[x, fval, exitflag, output] = linprog(f, A, b, ...)`).
/// @param f     Linear objective vector.
/// @param opts  Optional `[A, b, Aeq, beq, lb, ub, x0, options]`.
/// @param outs  Output slice `[x, fval, exitflag, output]`.
/// @param mr    Memory resource (`nullptr` for default).
NUMKIT_OPTIM_API void linprog(const Value &f, keel::ArrayRef<Value> opts,
                              keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Single-output @ref linprog returning solution vector `x`.
/// @param f     Linear objective vector.
/// @param opts  Optional `[A, b, Aeq, beq, lb, ub, x0, options]`.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Optimal solution column vector `x`.
[[nodiscard]] inline Value linprog(const Value &f,
                                   keel::ArrayRef<Value> opts = {},
                                   keel::Allocator *mr = nullptr)
{
    Value out;
    linprog(f, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

/// @brief Typed multi-output @ref linprog returning `ValueOut<N>`.
/// @tparam N    Output arity in `[2, 4]`.
/// @param f     Linear objective vector.
/// @param opts  Optional `[A, b, Aeq, beq, lb, ub, x0, options]`.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Structured-binding tuple `[x, fval, exitflag, output]`.
template <keel::usize N>
requires (N >= 2u && N <= 4u)
[[nodiscard]] inline ValueOut<N> linprog(const Value &f,
                                         keel::ArrayRef<Value> opts = {},
                                         keel::Allocator *mr = nullptr)
{
    Value buf[N];
    linprog(f, opts, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Constrained nonlinear minimization via SQP (`[x, fval, exitflag, output] = fmincon(...)`).
/// @param fn    Callable objective handle evaluated through \p ctx.
/// @param x0    Non-empty initial point vector/matrix.
/// @param opts  Optional `[A, b, Aeq, beq, lb, ub, nonlcon, options]`.
/// @param ctx   Active plugin context used to evaluate \p fn and `nonlcon`.
/// @param outs  Output slice `[x, fval, exitflag, output]`.
/// @param mr    Memory resource (`nullptr` for context/default).
NUMKIT_OPTIM_API void fmincon(const Value &fn, const Value &x0, keel::ArrayRef<Value> opts,
                              PluginContext *ctx, keel::MutArrayRef<Value> outs,
                              keel::Allocator *mr = nullptr);

/// @brief Single-output @ref fmincon returning minimizer `x`.
/// @param fn    Callable objective handle evaluated through \p ctx.
/// @param x0    Non-empty initial point vector/matrix.
/// @param opts  Optional `[A, b, Aeq, beq, lb, ub, nonlcon, options]`.
/// @param ctx   Active plugin context.
/// @param mr    Memory resource (`nullptr` for context/default).
/// @return      Minimizer `x` matching \p x0 shape.
[[nodiscard]] inline Value fmincon(const Value &fn, const Value &x0,
                                   keel::ArrayRef<Value> opts = {},
                                   PluginContext *ctx = nullptr,
                                   keel::Allocator *mr = nullptr)
{
    Value out;
    fmincon(fn, x0, opts, ctx, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

/// @brief Typed multi-output @ref fmincon returning `ValueOut<N>`.
/// @tparam N    Output arity in `[2, 4]`.
/// @param fn    Callable objective handle evaluated through \p ctx.
/// @param x0    Non-empty initial point vector/matrix.
/// @param opts  Optional `[A, b, Aeq, beq, lb, ub, nonlcon, options]`.
/// @param ctx   Active plugin context.
/// @param mr    Memory resource (`nullptr` for context/default).
/// @return      Structured-binding tuple `[x, fval, exitflag, output]`.
template <keel::usize N>
requires (N >= 2u && N <= 4u)
[[nodiscard]] inline ValueOut<N> fmincon(const Value &fn, const Value &x0,
                                         keel::ArrayRef<Value> opts = {},
                                         PluginContext *ctx = nullptr,
                                         keel::Allocator *mr = nullptr)
{
    Value buf[N];
    fmincon(fn, x0, opts, ctx, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @}

} // namespace numkit::optim
