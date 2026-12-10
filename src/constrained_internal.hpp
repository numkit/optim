#pragma once

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/md_ref.h>

#include <numkit/optim.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>

namespace numkit::optim::detail {

inline void requireX0RealNonempty(const Value &x0, keel::StringRef fn, keel::StringRef tag, keel::i32 pos)
{
    argcheck::ArgVoice v;
    v.badClass = tag;
    v.notReal = tag;
    v.empty = tag;
    argcheck::require(x0, fn, "x0", pos, argcheck::kNumericLogical,
                      argcheck::Attr::Real | argcheck::Attr::Nonempty, v);
}

inline keel::MatRef<keel::f64> readConstraintMat(const Value &m, keel::usize nCols,
                                                 keel::StringRef fn, keel::StringRef name,
                                                 keel::ArenaTemp &scratch)
{
    if (m.isUnset() || m.isEmpty()) return {};
    argcheck::requireNumericOrLogical(m, fn, name, 0, argcheck::Attr::Real);
    if (m.dims().cols() != nCols) {
        throw Error(keel::format("{}: {} must have {} columns", fn, name, nCols),
                    0, 0, fn, "", keel::format("numkit:{}:shapeMismatch", fn));
    }
    return keel::MatRef<keel::f64>(m.viewDouble(scratch), m.dims().rows(), nCols);
}

inline keel::ArrayRef<keel::f64> readConstraintVec(const Value &v, keel::usize expectedLen,
                                                   keel::StringRef fn, keel::StringRef name,
                                                   keel::ArenaTemp &scratch)
{
    if (v.isUnset() || v.isEmpty()) return {};
    argcheck::requireNumericOrLogical(v, fn, name, 0, argcheck::Attr::Real);
    if (v.numel() != expectedLen) {
        throw Error(keel::format("{}: {} length mismatch", fn, name),
                    0, 0, fn, "", keel::format("numkit:{}:shapeMismatch", fn));
    }
    return v.viewDouble(scratch);
}

inline const Value &optArg(keel::ArrayRef<Value> opts, keel::usize idx, const Value &emptyVal) noexcept
{
    return (idx < opts.size() && !opts[idx].isUnset()) ? opts[idx] : emptyVal;
}

inline void copyVecField(const Value &src, keel::Array<keel::f64> &dst)
{
    if (src.isEmpty()) {
        dst.clear();
        return;
    }
    const keel::usize n = src.numel();
    dst.resize(n);
    if (n > 0u) src.copyAsDouble(dst.data());
}

inline Value vecAsCol(keel::ArrayRef<keel::f64> v, keel::Allocator *mr)
{
    Value out = Value::matrix(v.size(), 1u, ValueType::DOUBLE, mr);
    if (!v.empty()) keel::copy_n(v.data(), v.size(), out.doubleDataMut());
    return out;
}

inline void emitVectorSolverOutputs(const stem::optim::VectorResult &res, const Value &xVal,
                                    const char *algo, keel::MutArrayRef<Value> outs,
                                    keel::Allocator *mr)
{
    if (!outs.empty()) outs[0] = xVal;
    if (outs.size() >= 2u) outs[1] = Value::scalar(res.fval, mr);
    if (outs.size() >= 3u) outs[2] = Value::scalar(keel::as<keel::f64>(res.exitflag), mr);
    if (outs.size() >= 4u) {
        Value st = Value::structure(mr);
        st.setField(0, "iterations", Value::scalar(keel::as<keel::f64>(res.iterations), mr));
        st.setField(0, "funcCount", Value::scalar(keel::as<keel::f64>(res.func_count), mr));
        st.setField(0, "algorithm", Value::fromString(algo, mr));
        st.setField(0, "message", Value::fromString("Optimization terminated.", mr));
        outs[3] = keel::move(st);
    }
}

} // namespace numkit::optim::detail
