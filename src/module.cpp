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
};

} // namespace

void install(PluginContext &ctx)
{
    ctx.registerFunctions(keel::ArrayRef<BuiltinEntry>(kOptimBuiltins, sizeof(kOptimBuiltins) / sizeof(kOptimBuiltins[0])));
    detail::registerEmbeddedMSources(ctx);
}

} // namespace numkit::optim
