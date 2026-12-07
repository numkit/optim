#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <stem/optim.h>

#include "optim_internal.hpp"

namespace numkit::optim {

void fminsearch(keel::MutArrayRef<Value> outs, FnHandle fn, const Value &x0,
                const Value &opts, keel::Allocator *mr)
{
    const keel::usize n = x0.numel();
    if (n == 0 || (!x0.isNumeric() && !x0.isLogical()) || x0.isComplex()) {
        throw Error("fminsearch: x0 must be a non-empty real numeric array",
                    0, 0, "fminsearch", "", "numkit:fminsearch:badX0");
    }
    const keel::f64 tol = detail::readTol(opts, 1e-4);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> x0buf(n, scratch.allocator());
    x0.copyAsDouble(x0buf.data());

    auto eval = [&](keel::ArrayRef<keel::f64> x) -> keel::f64 {
        return detail::evalVecToScalar(fn, x.data(), x.size(), mr);
    };
    const auto res = stem::optim::nelder_mead(eval, keel::ArrayRef<keel::f64>(x0buf.data(), n),
                                              tol, 500, scratch.allocator());
    if (!res.is_ok()) {
        throw Error("fminsearch: optimization failed", 0, 0, "fminsearch", "", "numkit:fminsearch:failed");
    }

    const keel::usize rows = (x0.dims().rows() == 1 && x0.dims().cols() >= 1) ? 1u : n;
    const keel::usize cols = (rows == 1u) ? n : 1u;
    Value r = Value::matrix(rows, cols, ValueType::DOUBLE, mr);
    keel::copy_n(res->x.data(), n, r.doubleDataMut());
    detail::emitOutputs(outs, fn, keel::move(r), "fminsearch", mr);
}

void fminsearch(keel::MutArrayRef<Value> outs, const Value &fn, const Value &x0, const Value &opts,
                keel::ArrayRef<Value> extra, PluginContext *ctx, keel::Allocator *mr)
{
    detail::checkPluginFn(fn, ctx, "fminsearch", mr);
    detail::PluginFnBridge bridge{ctx, &fn, extra};
    fminsearch(outs, bridge, x0, opts, mr);
}

Value fminsearch(FnHandle fn, const Value &x0, const Value &opts, keel::Allocator *mr)
{
    Value x;
    fminsearch(keel::MutArrayRef<Value>(&x, 1), fn, x0, opts, mr);
    return x;
}

} // namespace numkit::optim
