#include "optim_internal.hpp"

#include <keel/core.h>

#include <numkit/optim.hpp>
#include <numkit/sys/bind.hpp>
#include <numkit/sys/plugin.hpp>

namespace numkit::optim {

namespace {

constexpr BuiltinEntry kOptimBuiltins[] = {
    sys::entry<"optimset", &optimset, 0u, 1u>(),
    sys::entry<"optimget", &optimget, 2u, 1u>(),
    sys::entry<"optimoptions", &optimoptions, 1u, 1u>(),
    sys::entryMultiOptsCtx<"fzero", 2u, 3u, 4u, &fzero>(),
    sys::entryMultiOptsCtx<"fminbnd", 3u, 4u, 4u, &fminbnd>(),
    sys::entryMultiOptsCtx<"fminsearch", 2u, 3u, 4u, &fminsearch>(),
    sys::entryMultiOptsCtx<"fminunc", 2u, 2u, 4u, static_cast<void (*)(const Value &, const Value &, keel::ArrayRef<Value>, PluginContext *, keel::MutArrayRef<Value>, keel::Allocator *)>(&fminunc)>(),
    sys::entryMultiOptsCtx<"fsolve", 2u, 2u, 4u, static_cast<void (*)(const Value &, const Value &, keel::ArrayRef<Value>, PluginContext *, keel::MutArrayRef<Value>, keel::Allocator *)>(&fsolve)>(),
    sys::entryMultiOptsCtx<"lsqnonlin", 2u, 2u, 4u, static_cast<void (*)(const Value &, const Value &, keel::ArrayRef<Value>, PluginContext *, keel::MutArrayRef<Value>, keel::Allocator *)>(&lsqnonlin)>(),
    sys::entryMultiOptsCtx<"lsqcurvefit", 4u, 4u, 4u, static_cast<void (*)(const Value &, const Value &, const Value &, const Value &, keel::ArrayRef<Value>, PluginContext *, keel::MutArrayRef<Value>, keel::Allocator *)>(&lsqcurvefit)>(),
    sys::entryMultiOpts<"quadprog", 2u, 4u, static_cast<void (*)(const Value &, const Value &, keel::ArrayRef<Value>, keel::MutArrayRef<Value>, keel::Allocator *)>(&quadprog)>(),
    sys::entryMultiOpts<"linprog", 1u, 4u, static_cast<void (*)(const Value &, keel::ArrayRef<Value>, keel::MutArrayRef<Value>, keel::Allocator *)>(&linprog)>(),
    sys::entryMultiOptsCtx<"fmincon", 2u, 2u, 4u, static_cast<void (*)(const Value &, const Value &, keel::ArrayRef<Value>, PluginContext *, keel::MutArrayRef<Value>, keel::Allocator *)>(&fmincon)>(),
};

constexpr HelpItem kOptimHelp[] = {
    {"fzero", "fzero(FUN, X0, [OPTIONS])", "Root of nonlinear scalar function"},
    {"fminbnd", "fminbnd(FUN, X1, X2, [OPTIONS])", "Single-variable bounded function minimization"},
    {"fminsearch", "fminsearch(FUN, X0, [OPTIONS])", "Derivative-free Nelder-Mead minimization"},
    {"optimset", "optimset('Name', Value, ...)", "Create or modify optimizer options struct"},
    {"optimget", "VAL = optimget(OPTIONS, 'Name')", "Extract optimizer option"},
};

} // namespace

void install(PluginContext &ctx)
{
    ctx.registerFunctions(keel::ArrayRef<BuiltinEntry>(kOptimBuiltins, sizeof(kOptimBuiltins) / sizeof(kOptimBuiltins[0])));
    ctx.registerHelpTopic("optim", "Root finding and nonlinear optimization.",
                          false, keel::ArrayRef<HelpItem>(kOptimHelp));
}

} // namespace numkit::optim
