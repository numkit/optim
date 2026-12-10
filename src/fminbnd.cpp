#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <stem/optim.h>

#include "optim_internal.hpp"

namespace numkit::optim {

void fminbnd(FnHandle fn, const Value &x1, const Value &x2,
             const Value &opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::f64 lo = x1.toScalar();
    const keel::f64 hi = x2.toScalar();
    if (!keel::is_finite(lo) || !keel::is_finite(hi) || lo >= hi) {
        throw Error("fminbnd: lo < hi must be finite", 0, 0, "fminbnd", "", "numkit:fminbnd:badRange");
    }
    const keel::f64 tol = detail::readTol(opts, 1e-4);
    auto eval = [&](keel::f64 x) -> keel::f64 { return detail::evalScalar(fn, x, mr); };
    const auto res = stem::optim::brent_min(eval, lo, hi, tol, 200);
    if (!res.is_ok()) {
        throw Error("fminbnd: optimization failed", 0, 0, "fminbnd", "", "numkit:fminbnd:failed");
    }
    detail::emitOutputs(fn, Value::scalar(res->x, mr), "fminbnd", outs, mr);
}

void fminbnd(const Value &fn, const Value &x1, const Value &x2,
             const Value &opts, keel::ArrayRef<Value> extra, PluginContext *ctx,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    PluginContext::requireFuncHandle(fn, ctx, "fminbnd", mr);
    detail::PluginFnBridge bridge{ctx, &fn, extra};
    fminbnd(bridge, x1, x2, opts, outs, mr);
}

Value fminbnd(FnHandle fn, const Value &x1, const Value &x2, const Value &opts, keel::Allocator *mr)
{
    Value x;
    fminbnd(fn, x1, x2, opts, keel::MutArrayRef<Value>(&x, 1), mr);
    return x;
}

} // namespace numkit::optim
