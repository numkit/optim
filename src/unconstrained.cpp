#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <stem/optim.h>

#include "constrained_internal.hpp"
#include "optim_internal.hpp"

namespace numkit::optim {

void fminunc(const Value &fn, const Value &x0, keel::ArrayRef<Value> opts,
             PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    (void)opts;
    PluginContext::requireFuncHandle(fn, ctx, "fminunc", mr);
    detail::requireX0RealNonempty(x0, "fminunc", "badX0", 2);

    const keel::usize n = x0.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> x0buf(n, scratch.allocator());
    x0.copyAsDouble(x0buf.data());

    auto eval = [&](keel::ArrayRef<keel::f64> x) -> keel::f64 {
        const Value v = detail::wrapVecForX0(x.data(), x.size(), x0, mr);
        const Value r = ctx->callFunctionHandle(fn, keel::ArrayRef<Value>(&v, 1u));
        return r.isEmpty() ? keel::kNaN : r.toScalar();
    };
    const auto res = stem::optim::bfgs(eval, x0buf.as_ref(), stem::optim::BfgsOptions{}, scratch.allocator());
    if (!res.is_ok()) {
        throw Error("fminunc: optimization failed", 0, 0, "fminunc", "", "numkit:fminunc:failed");
    }
    Value xVal = detail::shapeFromX0(res->x.as_ref(), x0, mr);
    detail::emitVectorSolverOutputs(*res, keel::move(xVal), "quasi-newton", outs, mr);
}

void fsolve(const Value &fn, const Value &x0, keel::ArrayRef<Value> opts,
            PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    (void)opts;
    PluginContext::requireFuncHandle(fn, ctx, "fsolve", mr);
    detail::requireX0RealNonempty(x0, "fsolve", "badX0", 2);

    const keel::usize n = x0.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> x0buf(n, scratch.allocator());
    x0.copyAsDouble(x0buf.data());

    auto resFn = [&](keel::ArrayRef<keel::f64> x, keel::Array<keel::f64> &fOut) -> bool {
        const Value v = detail::wrapVecForX0(x.data(), x.size(), x0, mr);
        const Value r = ctx->callFunctionHandle(fn, keel::ArrayRef<Value>(&v, 1u));
        if (!r.isNumeric() && !r.isLogical()) return false;
        fOut.resize(r.numel());
        if (!fOut.empty()) r.copyAsDouble(fOut.data());
        return true;
    };

    stem::optim::LmOptions lmOpts;
    lmOpts.central_diff = false;
    lmOpts.lambda0 = 1e-2;
    const auto res = stem::optim::levenberg_marquardt(resFn, x0buf.as_ref(), lmOpts, scratch.allocator());
    if (!res.is_ok()) {
        throw Error("fsolve: optimization failed", 0, 0, "fsolve", "", "numkit:fsolve:failed");
    }

    const bool isRow = (x0.dims().rows() == 1u);
    Value xVal = detail::shapeFromX0(res->x.as_ref(), x0, mr);
    if (!outs.empty()) outs[0] = keel::move(xVal);
    if (outs.size() >= 2u) {
        const keel::usize m = res->residual.size();
        Value fVal = Value::matrix(isRow ? 1u : m, isRow ? m : 1u, ValueType::DOUBLE, mr);
        if (m > 0u) keel::copy_n(res->residual.data(), m, fVal.doubleDataMut());
        outs[1] = keel::move(fVal);
    }
    if (outs.size() >= 3u) {
        const keel::f64 ef = (keel::sqrt(res->resnorm) < 1e-6) ? 1.0 : 0.0;
        outs[2] = Value::scalar(ef, mr);
    }
    if (outs.size() >= 4u) {
        Value st = Value::structure(mr);
        st.setField(0, "iterations", Value::scalar(keel::as<keel::f64>(res->iterations), mr));
        st.setField(0, "funcCount", Value::scalar(keel::as<keel::f64>(res->func_count), mr));
        st.setField(0, "algorithm", Value::fromString("levenberg-marquardt", mr));
        st.setField(0, "message", Value::fromString("Equation solved.", mr));
        outs[3] = keel::move(st);
    }
}

} // namespace numkit::optim
