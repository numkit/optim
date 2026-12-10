#pragma once

#include <keel/algo.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <stem/optim.h>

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

inline keel::f64 readTol(const Value &opts, keel::f64 fallback, keel::StringRef field = "TolX")
{
    if (opts.isEmpty()) return fallback;
    if (opts.isStruct()) {
        if (const Value *tv = opts.tryFieldIgnoreCase(field)) {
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

inline void fillNelderMeadOpts(const Value &opts, keel::usize n, stem::optim::NelderMeadOptions &out)
{
    const keel::i32 defMax = keel::as<keel::i32>(200u * n);
    out.max_iter = defMax;
    out.max_fun_evals = defMax;
    if (opts.isStruct()) {
        out.tol_x = readTol(opts, 1e-4, "TolX");
        out.tol_fun = readTol(opts, 1e-4, "TolFun");
        if (const Value *mi = opts.tryFieldIgnoreCase("MaxIter")) {
            if (mi->isNumeric() && mi->isScalar() && !mi->isEmpty())
                out.max_iter = keel::as<keel::i32>(mi->toScalar());
        }
        if (const Value *mf = opts.tryFieldIgnoreCase("MaxFunEvals")) {
            if (mf->isNumeric() && mf->isScalar() && !mf->isEmpty())
                out.max_fun_evals = keel::as<keel::i32>(mf->toScalar());
        }
        return;
    }
    const keel::f64 t = readTol(opts, 1e-4, "TolX");
    out.tol_x = t;
    out.tol_fun = t;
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

inline Value shapeFromX0(keel::ArrayRef<keel::f64> data, const Value &x0, keel::Allocator *mr)
{
    const keel::usize n = data.size();
    const keel::usize rows = (x0.dims().rows() == 1u && x0.dims().cols() >= 1u) ? 1u : n;
    const keel::usize cols = (rows == 1u) ? n : 1u;
    Value r = Value::matrix(rows, cols, ValueType::DOUBLE, mr);
    keel::copy_n(data.data(), n, r.doubleDataMut());
    return r;
}

inline Value wrapVecForX0(const keel::f64 *x, keel::usize n, const Value &x0, keel::Allocator *mr)
{
    const keel::usize rows = (x0.dims().rows() == 1u) ? 1u : n;
    const keel::usize cols = (rows == 1u) ? n : 1u;
    Value v = Value::matrixUninit(rows, cols, ValueType::DOUBLE, mr);
    keel::copy_n(x, n, v.doubleDataMut());
    return v;
}

inline void emitOutputs(FnHandle fn, const Value &x, const char *who,
                        keel::MutArrayRef<Value> outs, keel::Allocator *mr,
                        keel::f64 knownFval = keel::kNaN, keel::i32 iterations = 1,
                        keel::usize funcCount = 1u, keel::i32 exitflag = 1)
{
    if (!outs.empty()) outs[0] = x;
    if (outs.size() >= 2) {
        keel::f64 fv = knownFval;
        if (keel::is_nan(fv)) {
            Value fval;
            Value args[1] = {x};
            fn(keel::ArrayRef<Value>(args, 1), keel::MutArrayRef<Value>(&fval, 1), mr);
            fv = fval.isEmpty() ? keel::kNaN : fval.toScalar();
        }
        outs[1] = Value::scalar(fv, mr);
    }
    if (outs.size() >= 3) outs[2] = Value::scalar(keel::as<keel::f64>(exitflag), mr);
    if (outs.size() >= 4) {
        Value st = Value::structure(mr);
        st.setField(0, "iterations", Value::scalar(keel::as<keel::f64>(iterations), mr));
        st.setField(0, "funcCount", Value::scalar(keel::as<keel::f64>(funcCount), mr));
        st.setField(0, "algorithm", Value::fromString(who, mr));
        st.setField(0, "message", Value::fromString("Optimization terminated.", mr));
        outs[3] = keel::move(st);
    }
}

} // namespace numkit::optim::detail
