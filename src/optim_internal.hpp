#pragma once

#include <keel/algo.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/optim.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>

namespace numkit::optim::detail {

struct PluginFnBridge {
    PluginContext *ctx;
    const Value *fn;
    keel::ArrayRef<Value> extra;

    void operator()(keel::ArrayRef<Value> ar, keel::MutArrayRef<Value> ou, keel::Allocator *) const
    {
        ctx->callFunctionHandleInto(*fn, ar, extra, ou);
    }
};

inline keel::f64 readTol(const Value &opts, keel::f64 fallback)
{
    if (opts.isEmpty()) return fallback;
    if (opts.isStruct()) {
        if (const Value *tv = opts.tryFieldIgnoreCase("TolX")) {
            if (tv->isNumeric() && tv->isScalar() && !tv->isEmpty()) {
                const keel::f64 t = tv->toScalar();
                return (t > 0.0) ? t : fallback;
            }
        }
        return fallback;
    }
    const keel::f64 t = opts.toScalar();
    return (t > 0.0) ? t : fallback;
}

inline keel::f64 evalScalar(FnHandle fn, keel::f64 x, keel::Allocator *mr)
{
    Value arg = Value::scalar(x, mr);
    Value out;
    fn(keel::ArrayRef<Value>(&arg, 1), keel::MutArrayRef<Value>(&out, 1), mr);
    if (!out.isScalar() && out.numel() != 1) {
        throw Error("callback: handle must return a scalar value", 0, 0, "callback", "", "numkit:callback:nonScalar");
    }
    return out.toScalar();
}

inline keel::f64 evalVecToScalar(FnHandle fn, const keel::f64 *x, keel::usize n, keel::Allocator *mr)
{
    Value v = Value::fromRow(keel::ArrayRef<keel::f64>(x, n), mr);
    Value out;
    Value args[1] = {keel::move(v)};
    fn(keel::ArrayRef<Value>(args, 1), keel::MutArrayRef<Value>(&out, 1), mr);
    return out.toScalar();
}

inline void emitOutputs(FnHandle fn, const Value &x, const char *who,
                        keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!outs.empty()) outs[0] = x;
    if (outs.size() >= 2) {
        Value fval;
        Value args[1] = {x};
        fn(keel::ArrayRef<Value>(args, 1), keel::MutArrayRef<Value>(&fval, 1), mr);
        const keel::f64 fv = fval.isEmpty() ? keel::kNaN : fval.toScalar();
        outs[1] = Value::scalar(fv, mr);
    }
    if (outs.size() >= 3) outs[2] = Value::scalar(1.0, mr);
    if (outs.size() >= 4) {
        Value st = Value::structure(mr);
        st.setField(0, "iterations", Value::scalar(1.0, mr));
        st.setField(0, "funcCount", Value::scalar(1.0, mr));
        st.setField(0, "algorithm", Value::fromString(who, mr));
        st.setField(0, "message", Value::fromString("Optimization terminated.", mr));
        outs[3] = keel::move(st);
    }
}

void registerEmbeddedLinprog(PluginContext &ctx);
void registerEmbeddedFsolve(PluginContext &ctx);
void registerEmbeddedFminunc(PluginContext &ctx);
void registerEmbeddedLsqnonlin(PluginContext &ctx);
void registerEmbeddedQuadprog(PluginContext &ctx);
void registerEmbeddedFminconA(PluginContext &ctx);
void registerEmbeddedFminconB(PluginContext &ctx);
void registerEmbeddedFzeroA(PluginContext &ctx);
void registerEmbeddedFzeroB(PluginContext &ctx);
void registerEmbeddedFminsearch(PluginContext &ctx);

inline void registerEmbeddedMSources(PluginContext &ctx)
{
    registerEmbeddedFzeroA(ctx);
    registerEmbeddedFzeroB(ctx);
    registerEmbeddedFminsearch(ctx);
    registerEmbeddedFminunc(ctx);
    registerEmbeddedFsolve(ctx);
    registerEmbeddedLsqnonlin(ctx);
    registerEmbeddedQuadprog(ctx);
    registerEmbeddedLinprog(ctx);
    registerEmbeddedFminconA(ctx);
    registerEmbeddedFminconB(ctx);
}

} // namespace numkit::optim::detail
