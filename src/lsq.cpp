#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/vmath.h>
#include <stem/optim.h>

#include "constrained_internal.hpp"
#include "optim_internal.hpp"

namespace numkit::optim {

namespace {

void emitLsqOutputs(const stem::optim::ResidualResult &res, const Value &p0,
                    keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!outs.empty()) outs[0] = detail::shapeFromX0(res.x.as_ref(), p0, mr);
    if (outs.size() >= 2u) outs[1] = Value::scalar(res.resnorm, mr);
    if (outs.size() >= 3u) outs[2] = detail::vecAsCol(res.residual.as_ref(), mr);
    if (outs.size() >= 4u) outs[3] = Value::scalar(keel::as<keel::f64>(res.exitflag), mr);
}

} // namespace

void lsqnonlin(const Value &fn, const Value &p0, keel::ArrayRef<Value> opts,
               PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    PluginContext::requireFuncHandle(fn, ctx, "lsqnonlin", mr);
    if ((!opts.empty() && !opts[0].isEmpty()) || (opts.size() >= 2u && !opts[1].isEmpty())) {
        throw Error("lsqnonlin: bound constraints (lb/ub) are not yet supported",
                    0, 0, "lsqnonlin", "", "numkit:lsqnonlin:bounds");
    }
    detail::requireX0RealNonempty(p0, "lsqnonlin", "badP0", 2);

    const keel::usize n = p0.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> p0buf(n, scratch.allocator());
    p0.copyAsDouble(p0buf.data());

    auto resFn = [&](keel::ArrayRef<keel::f64> x, keel::Array<keel::f64> &fOut) -> bool {
        const Value pv = detail::wrapVecForX0(x.data(), x.size(), p0, mr);
        const Value r = ctx->callFunctionHandle(fn, keel::ArrayRef<Value>(&pv, 1u));
        if (!r.isNumeric() && !r.isLogical()) return false;
        fOut.resize(r.numel());
        if (!fOut.empty()) r.copyAsDouble(fOut.data());
        return true;
    };

    stem::optim::LmOptions lmOpts;
    lmOpts.central_diff = true;
    lmOpts.lambda0 = 1e-3;
    const auto res = stem::optim::levenberg_marquardt(resFn, p0buf.as_ref(), lmOpts, scratch.allocator());
    if (!res.is_ok()) {
        throw Error("lsqnonlin: optimization failed", 0, 0, "lsqnonlin", "", "numkit:lsqnonlin:failed");
    }
    emitLsqOutputs(*res, p0, outs, mr);
}

void lsqcurvefit(const Value &fn, const Value &p0, const Value &xdata, const Value &ydata,
                 keel::ArrayRef<Value> opts, PluginContext *ctx,
                 keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    PluginContext::requireFuncHandle(fn, ctx, "lsqcurvefit", mr);
    if ((!opts.empty() && !opts[0].isEmpty()) || (opts.size() >= 2u && !opts[1].isEmpty())) {
        throw Error("lsqcurvefit: bound constraints (lb/ub) are not yet supported",
                    0, 0, "lsqcurvefit", "", "numkit:lsqcurvefit:bounds");
    }
    detail::requireX0RealNonempty(p0, "lsqcurvefit", "badP0", 2);
    argcheck::requireNumericOrLogical(ydata, "lsqcurvefit", "ydata", 4, argcheck::Attr::Real);

    const keel::usize n = p0.numel();
    const keel::usize m = ydata.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> p0buf(n, scratch.allocator());
    p0.copyAsDouble(p0buf.data());
    keel::Array<keel::f64> yRef(m, scratch.allocator());
    if (m > 0u) ydata.copyAsDouble(yRef.data());

    auto resFn = [&](keel::ArrayRef<keel::f64> x, keel::Array<keel::f64> &fOut) -> bool {
        Value pv = detail::wrapVecForX0(x.data(), x.size(), p0, mr);
        Value args[2] = {keel::move(pv), xdata};
        const Value r = ctx->callFunctionHandle(fn, keel::ArrayRef<Value>(args, 2u));
        if ((!r.isNumeric() && !r.isLogical()) || r.numel() != m) return false;
        fOut.resize(m);
        if (m > 0u) {
            r.copyAsDouble(fOut.data());
            keel::vmath::sub(fOut.data(), yRef.data(), fOut.data(), m);
        }
        return true;
    };

    stem::optim::LmOptions lmOpts;
    lmOpts.central_diff = true;
    lmOpts.lambda0 = 1e-3;
    const auto res = stem::optim::levenberg_marquardt(resFn, p0buf.as_ref(), lmOpts, scratch.allocator());
    if (!res.is_ok()) {
        throw Error("lsqcurvefit: optimization failed", 0, 0, "lsqcurvefit", "", "numkit:lsqcurvefit:failed");
    }
    emitLsqOutputs(*res, p0, outs, mr);
}

} // namespace numkit::optim
