#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <stem/optim.h>

#include "optim_internal.hpp"

namespace numkit::optim {

void fminsearch(FnHandle fn, const Value &x0, const Value &opts,
                keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::ArgVoice x0Voice;
    x0Voice.badClass = "badX0";
    x0Voice.notReal = "badX0";
    x0Voice.empty = "badX0";
    argcheck::require(x0, "fminsearch", "x0", 2, argcheck::kNumericLogical,
                      argcheck::Attr::Real | argcheck::Attr::Nonempty, x0Voice);
    const keel::usize n = x0.numel();
    stem::optim::NelderMeadOptions nmOpts;
    detail::fillNelderMeadOpts(opts, n, nmOpts);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> x0buf(n, scratch.allocator());
    x0.copyAsDouble(x0buf.data());

    auto eval = [&](keel::ArrayRef<keel::f64> x) -> keel::f64 {
        const Value v = detail::wrapVecForX0(x.data(), x.size(), x0, mr);
        Value out;
        fn(keel::ArrayRef<Value>(&v, 1), keel::MutArrayRef<Value>(&out, 1), mr);
        return out.toScalar();
    };
    const auto res = stem::optim::nelder_mead(eval, keel::ArrayRef<keel::f64>(x0buf.data(), n),
                                              nmOpts, scratch.allocator());
    if (!res.is_ok()) {
        throw Error("fminsearch: optimization failed", 0, 0, "fminsearch", "", "numkit:fminsearch:failed");
    }

    Value r = detail::shapeFromX0(res->x.as_ref(), x0, mr);
    detail::emitOutputs(fn, keel::move(r), "Nelder-Mead simplex direct search", outs, mr,
                        res->fval, res->iterations, res->func_count, res->exitflag);
}

void fminsearch(const Value &fn, const Value &x0, const Value &opts,
                keel::ArrayRef<Value> extra, PluginContext *ctx,
                keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    PluginContext::requireFuncHandle(fn, ctx, "fminsearch", mr);
    detail::PluginFnBridge bridge{ctx, &fn, extra};
    fminsearch(bridge, x0, opts, outs, mr);
}

Value fminsearch(FnHandle fn, const Value &x0, const Value &opts, keel::Allocator *mr)
{
    Value x;
    fminsearch(fn, x0, opts, keel::MutArrayRef<Value>(&x, 1), mr);
    return x;
}

} // namespace numkit::optim
