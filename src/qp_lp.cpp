#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/core.h>
#include <stem/optim.h>

#include "constrained_internal.hpp"
#include "optim_internal.hpp"

namespace numkit::optim {

void quadprog(const Value &H, const Value &f, keel::ArrayRef<Value> opts,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::requireNumericOrLogical(H, "quadprog", "H", 1, argcheck::Attr::Real | argcheck::Attr::Nonempty);
    argcheck::requireNumericOrLogical(f, "quadprog", "f", 2, argcheck::Attr::Real | argcheck::Attr::Nonempty);
    const keel::usize n = H.dims().rows();
    if (H.dims().cols() != n || f.numel() != n) {
        throw Error("quadprog: H must be symmetric N-by-N and f length N",
                    0, 0, "quadprog", "", "numkit:quadprog:badH");
    }

    const Value emptyVal;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::MatRef<keel::f64> hMat(H.viewDouble(scratch), n, n);
    const keel::ArrayRef<keel::f64> fVec = f.viewDouble(scratch);
    const keel::MatRef<keel::f64> aMat = detail::readConstraintMat(detail::optArg(opts, 0u, emptyVal), n, "quadprog", "A", scratch);
    const keel::ArrayRef<keel::f64> bVec = detail::readConstraintVec(detail::optArg(opts, 1u, emptyVal), aMat.rows(), "quadprog", "b", scratch);
    const keel::MatRef<keel::f64> aeqMat = detail::readConstraintMat(detail::optArg(opts, 2u, emptyVal), n, "quadprog", "Aeq", scratch);
    const keel::ArrayRef<keel::f64> beqVec = detail::readConstraintVec(detail::optArg(opts, 3u, emptyVal), aeqMat.rows(), "quadprog", "beq", scratch);
    const keel::ArrayRef<keel::f64> lbVec = detail::readConstraintVec(detail::optArg(opts, 4u, emptyVal), n, "quadprog", "lb", scratch);
    const keel::ArrayRef<keel::f64> ubVec = detail::readConstraintVec(detail::optArg(opts, 5u, emptyVal), n, "quadprog", "ub", scratch);

    const auto res = stem::optim::quadprog(
        hMat, fVec, aMat, bVec, aeqMat, beqVec, lbVec, ubVec,
        stem::optim::QpOptions{}, scratch.allocator());
    if (!res.is_ok()) {
        if (res.error().code == keel::ErrorCode::InvalidData ||
            res.error().code == keel::ErrorCode::Singular) {
            throw Error("quadprog: H must be symmetric positive definite",
                        0, 0, "quadprog", "", "numkit:quadprog:notSymPosDef");
        }
        throw Error("quadprog: optimization failed", 0, 0, "quadprog", "", "numkit:quadprog:failed");
    }
    detail::emitVectorSolverOutputs(*res, detail::vecAsCol(res->x.as_ref(), mr), "interior-point-convex", outs, mr);
}

void linprog(const Value &f, keel::ArrayRef<Value> opts,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::requireNumericOrLogical(f, "linprog", "f", 1, argcheck::Attr::Real | argcheck::Attr::Nonempty);
    const keel::usize n = f.numel();
    const Value emptyVal;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> fVec = f.viewDouble(scratch);
    const keel::MatRef<keel::f64> aMat = detail::readConstraintMat(detail::optArg(opts, 0u, emptyVal), n, "linprog", "A", scratch);
    const keel::ArrayRef<keel::f64> bVec = detail::readConstraintVec(detail::optArg(opts, 1u, emptyVal), aMat.rows(), "linprog", "b", scratch);
    const keel::MatRef<keel::f64> aeqMat = detail::readConstraintMat(detail::optArg(opts, 2u, emptyVal), n, "linprog", "Aeq", scratch);
    const keel::ArrayRef<keel::f64> beqVec = detail::readConstraintVec(detail::optArg(opts, 3u, emptyVal), aeqMat.rows(), "linprog", "beq", scratch);
    const keel::ArrayRef<keel::f64> lbVec = detail::readConstraintVec(detail::optArg(opts, 4u, emptyVal), n, "linprog", "lb", scratch);
    const keel::ArrayRef<keel::f64> ubVec = detail::readConstraintVec(detail::optArg(opts, 5u, emptyVal), n, "linprog", "ub", scratch);

    const auto res = stem::optim::linprog(
        fVec, aMat, bVec, aeqMat, beqVec, lbVec, ubVec,
        stem::optim::LpOptions{}, scratch.allocator());
    if (!res.is_ok()) {
        throw Error("linprog: optimization failed", 0, 0, "linprog", "", "numkit:linprog:failed");
    }
    detail::emitVectorSolverOutputs(*res, detail::vecAsCol(res->x.as_ref(), mr), "dual-simplex", outs, mr);
}

} // namespace numkit::optim
