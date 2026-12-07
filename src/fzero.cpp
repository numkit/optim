#include <keel/algo.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <stem/optim.h>

#include "optim_internal.hpp"

namespace numkit::optim {

namespace {

keel::f64 brentSolve(FnHandle fn, keel::f64 a, keel::f64 b, keel::f64 tol, keel::Allocator *mr)
{
    auto eval = [&](keel::f64 x) -> keel::f64 { return detail::evalScalar(fn, x, mr); };
    const auto res = stem::optim::brent_root(eval, a, b, tol, 200);
    if (!res.is_ok()) {
        if (res.error().code == keel::ErrorCode::InvalidArgument) {
            throw Error("fzero: f(a) and f(b) must have opposite signs "
                        "(no sign change in the supplied interval)",
                        0, 0, "fzero", "", "numkit:fzero:noSignChange");
        }
        throw Error("fzero: failed to converge within iteration limit",
                    0, 0, "fzero", "", "numkit:fzero:noConverge");
    }
    return res->x;
}

} // namespace

void fzero(FnHandle fn, const Value &x0, const Value &opts,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::ArgVoice x0Voice;
    x0Voice.badClass = "badX0";
    x0Voice.notReal = "badX0";
    argcheck::require(x0, "fzero", "x0", 2, argcheck::kNumericLogical, argcheck::Attr::Real, x0Voice);
    const keel::f64 tol = detail::readTol(opts, 1e-15);
    keel::f64 root = 0.0;
    if (x0.numel() == 1) {
        const keel::f64 start = x0.toScalar();
        if (!keel::is_finite(start)) {
            throw Error("fzero: x0 must be finite", 0, 0, "fzero", "", "numkit:fzero:badX0");
        }
        auto eval = [&](keel::f64 x) -> keel::f64 { return detail::evalScalar(fn, x, mr); };
        const auto br = stem::optim::find_bracket(eval, start, 60);
        if (!br.is_ok()) {
            throw Error("fzero: failed to find a bracket containing a sign change near x0",
                        0, 0, "fzero", "", "numkit:fzero:noBracket");
        }
        keel::f64 a = br->a;
        keel::f64 b = br->b;
        if (a == b) root = a;
        else {
            if (a > b) keel::swap(a, b);
            root = brentSolve(fn, a, b, tol, mr);
        }
    } else if (x0.numel() == 2) {
        keel::f64 ab[2]{};
        x0.copyAsDouble(ab);
        if (!keel::is_finite(ab[0]) || !keel::is_finite(ab[1]) || ab[0] >= ab[1]) {
            throw Error("fzero: interval [a, b] must satisfy a < b and be finite",
                        0, 0, "fzero", "", "numkit:fzero:badInterval");
        }
        root = brentSolve(fn, ab[0], ab[1], tol, mr);
    } else {
        throw Error("fzero: 2nd argument must be a scalar x0 or a 2-element interval [a, b]",
                    0, 0, "fzero", "", "numkit:fzero:badX0");
    }
    detail::emitOutputs(fn, Value::scalar(root, mr), "fzero", outs, mr);
}

void fzero(const Value &fn, const Value &x0, const Value &opts,
           keel::ArrayRef<Value> extra, PluginContext *ctx,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    PluginContext::requireFuncHandle(fn, ctx, "fzero", mr);
    detail::PluginFnBridge bridge{ctx, &fn, extra};
    fzero(bridge, x0, opts, outs, mr);
}

Value fzero(FnHandle fn, const Value &x0, const Value &opts, keel::Allocator *mr)
{
    Value x;
    fzero(fn, x0, opts, keel::MutArrayRef<Value>(&x, 1), mr);
    return x;
}

} // namespace numkit::optim
