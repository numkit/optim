#pragma once

#include <keel/algo.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/optim.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/error.hpp>

namespace numkit::optim::detail {

struct PluginFnBridge {
    PluginContext *ctx;
    const Value *fn;
    keel::ArrayRef<Value> extra;

    void operator()(keel::ArrayRef<Value> ar, keel::MutArrayRef<Value> ou, keel::Allocator *) const
    {
        if (extra.empty()) {
            auto r = ctx->callFunctionHandleMulti(*fn, ar, ou.size());
            for (keel::usize i = 0; i < ou.size() && i < r.size(); ++i) ou[i] = keel::move(r[i]);
            return;
        }
        keel::Array<Value> full;
        full.reserve(ar.size() + extra.size());
        for (keel::usize i = 0; i < ar.size(); ++i) full.push_back(ar[i]);
        for (keel::usize i = 0; i < extra.size(); ++i) full.push_back(extra[i]);
        auto r = ctx->callFunctionHandleMulti(*fn, full.as_ref(), ou.size());
        for (keel::usize i = 0; i < ou.size() && i < r.size(); ++i) ou[i] = keel::move(r[i]);
    }
};

inline void checkPluginFn(const Value &fn, PluginContext *ctx, const char *who, keel::Allocator *&mr)
{
    if (!ctx) {
        throw Error(keel::format("{}: null PluginContext for handle dispatch", who),
                    0, 0, who, "", keel::format_small<96>("numkit:{}:nullContext", who));
    }
    if (!fn.isFuncHandle()) {
        throw Error(keel::format("{}: 1st argument must be a function handle", who),
                    0, 0, who, "", keel::format_small<96>("numkit:{}:fnType", who));
    }
    if (!mr) mr = ctx->allocator();
}

inline keel::f64 readTol(const Value &opts, keel::f64 fallback)
{
    if (opts.isEmpty()) return fallback;
    if (opts.isStruct()) {
        for (const auto &fn : opts.fieldNamesInOrder()) {
            if (fn.equals_ignore_ascii_case("TolX")) {
                const Value &tv = opts.field(fn);
                if (tv.isNumeric() && tv.isScalar() && !tv.isEmpty()) {
                    const keel::f64 t = tv.toScalar();
                    return (t > 0.0) ? t : fallback;
                }
                break;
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
    Value v = Value::matrix(1, n, ValueType::DOUBLE, mr);
    if (n > 0) keel::copy_n(x, n, v.doubleDataMut());
    Value out;
    Value args[1] = {keel::move(v)};
    fn(keel::ArrayRef<Value>(args, 1), keel::MutArrayRef<Value>(&out, 1), mr);
    return out.toScalar();
}

inline void emitOutputs(keel::MutArrayRef<Value> outs, FnHandle fn, const Value &x,
                        const char *who, keel::Allocator *mr)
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

} // namespace numkit::optim::detail
