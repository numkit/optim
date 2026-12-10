#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <stem/optim.h>

#include "constrained_internal.hpp"
#include "optim_internal.hpp"

namespace numkit::optim {

void fmincon(const Value &fn, const Value &x0, keel::ArrayRef<Value> opts,
             PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    PluginContext::requireFuncHandle(fn, ctx, "fmincon", mr);
    detail::requireX0RealNonempty(x0, "fmincon", "badX0", 2);

    const keel::usize n = x0.numel();
    const Value emptyVal;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> x0buf(n, scratch.allocator());
    x0.copyAsDouble(x0buf.data());

    const keel::MatRef<keel::f64> aMat = detail::readConstraintMat(detail::optArg(opts, 0u, emptyVal), n, "fmincon", "A", scratch);
    const keel::ArrayRef<keel::f64> bVec = detail::readConstraintVec(detail::optArg(opts, 1u, emptyVal), aMat.rows(), "fmincon", "b", scratch);
    const keel::MatRef<keel::f64> aeqMat = detail::readConstraintMat(detail::optArg(opts, 2u, emptyVal), n, "fmincon", "Aeq", scratch);
    const keel::ArrayRef<keel::f64> beqVec = detail::readConstraintVec(detail::optArg(opts, 3u, emptyVal), aeqMat.rows(), "fmincon", "beq", scratch);
    const keel::ArrayRef<keel::f64> lbVec = detail::readConstraintVec(detail::optArg(opts, 4u, emptyVal), n, "fmincon", "lb", scratch);
    const keel::ArrayRef<keel::f64> ubVec = detail::readConstraintVec(detail::optArg(opts, 5u, emptyVal), n, "fmincon", "ub", scratch);
    const Value &nonlconVal = detail::optArg(opts, 6u, emptyVal);
    if (!nonlconVal.isEmpty() && !nonlconVal.isFuncHandle()) {
        throw Error("fmincon: nonlcon must be a function handle",
                    0, 0, "fmincon", "", "numkit:fmincon:badNonlcon");
    }

    auto objFn = [&](keel::ArrayRef<keel::f64> x) -> keel::f64 {
        const Value v = detail::wrapVecForX0(x.data(), x.size(), x0, mr);
        const Value r = ctx->callFunctionHandle(fn, keel::ArrayRef<Value>(&v, 1u));
        return r.isEmpty() ? keel::kNaN : r.toScalar();
    };

    auto nlcFn = [&](keel::ArrayRef<keel::f64> x,
                     keel::Array<keel::f64> &cOut,
                     keel::Array<keel::f64> &ceqOut) -> bool {
        const Value v = detail::wrapVecForX0(x.data(), x.size(), x0, mr);
        const auto res = ctx->callFunctionHandleMulti(nonlconVal, keel::ArrayRef<Value>(&v, 1u), 2u);
        if (res.empty()) return false;
        detail::copyVecField(res[0], cOut);
        if (res.size() >= 2u) detail::copyVecField(res[1], ceqOut);
        else ceqOut.clear();
        return true;
    };

    const stem::optim::NonlconFn nlc = nonlconVal.isEmpty()
        ? stem::optim::NonlconFn{}
        : stem::optim::NonlconFn(nlcFn);
    const auto res = stem::optim::sqp(
        objFn, x0buf.as_ref(), aMat, bVec, aeqMat, beqVec, lbVec, ubVec,
        nlc, stem::optim::SqpOptions{}, scratch.allocator());
    if (!res.is_ok()) {
        throw Error("fmincon: optimization failed", 0, 0, "fmincon", "", "numkit:fmincon:failed");
    }
    Value xVal = detail::shapeFromX0(res->x.as_ref(), x0, mr);
    detail::emitVectorSolverOutputs(*res, keel::move(xVal), "sqp", outs, mr);
}

} // namespace numkit::optim
