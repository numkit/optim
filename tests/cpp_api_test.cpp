#include <cmath>

#include <gtest/gtest.h>

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/optim.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/error.hpp>

namespace {

using namespace numkit;

struct MockOptimContext final : PluginContext {
    struct Rec { keel::String name; BuiltinFn fn; };
    keel::Array<Rec> funcs;

    keel::Allocator *allocator() const noexcept override { return nullptr; }
    void registerFunction(keel::StringRef, keel::StringRef, BuiltinFn) override {}
    void registerFunction(keel::StringRef name, BuiltinFn fn) override {
        funcs.push_back(Rec{keel::String(name), fn});
    }
    void registerHostCallback(keel::StringRef, keel::StringRef, HostCallbackFn,
                              OpaqueFnPtr, void *) override {}
    sys::RngContext &rng() override { throw Error("unused", 0, 0, "mock", "", "numkit:mock:unused"); }
    FsContext::ResolvedPath resolvePath(keel::StringRef) const override { return {}; }

    keel::Array<Value> callFunctionHandleMulti(const Value &handle, keel::ArrayRef<Value> args,
                                               keel::usize, Environment *) override {
        keel::Array<Value> out(1);
        const keel::String tag = handle.toString();
        const keel::f64 x = args[0].toScalar();
        if (tag == "quad_shift") {
            const keel::f64 a = (args.size() > 1) ? args[1].toScalar() : 0.0;
            const keel::f64 b = (args.size() > 2) ? args[2].toScalar() : 0.0;
            out[0] = Value::scalar((x - a) * (x - a) + b);
        } else {
            out[0] = Value::scalar(x * x - 2.0);
        }
        return out;
    }

    const Rec *findFn(const char *n) const {
        for (keel::usize i = 0; i < funcs.size(); ++i) {
            if (funcs[i].name == n) return &funcs[i];
        }
        return nullptr;
    }
};

TEST(OptimCppApi, OptionsRoundTrip)
{
    Value a1[4] = { Value::fromString("TolX"), Value::scalar(1e-9), Value::fromString("Display"), Value::fromString("off") };
    Value o1 = optim::optimset(keel::ArrayRef<Value>(a1, 4));
    EXPECT_NEAR(optim::optimget(o1, Value::fromString("TolX")).toScalar(), 1e-9, 1e-15);
    EXPECT_EQ(optim::optimget(o1, Value::fromString("display")).toString(), "off");
    EXPECT_TRUE(optim::optimget(o1, Value::fromString("TolFun")).isEmpty());
    EXPECT_NEAR(optim::optimget(o1, Value::fromString("TolFun"), Value::scalar(1e-5)).toScalar(), 1e-5, 1e-15);

    Value oo = optim::optimoptions(Value::fromString("fmincon"), keel::ArrayRef<Value>(a1, 2));
    EXPECT_EQ(oo.field("SolverName").toString(), "fmincon");
    EXPECT_NEAR(oo.field("TolX").toScalar(), 1e-9, 1e-15);
}

TEST(OptimCppApi, FzeroScalarAndBracketMultiOut)
{
    auto f = [](keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr) {
        const keel::f64 x = args[0].toScalar();
        outs[0] = Value::scalar(x * x - 2.0, mr);
    };
    Value r = optim::fzero(f, Value::scalar(1.5));
    EXPECT_NEAR(r.toScalar(), std::sqrt(2.0), 1e-12);

    Value iv = Value::matrix(1, 2, ValueType::DOUBLE);
    iv.doubleDataMut()[0] = 0.0;
    iv.doubleDataMut()[1] = 2.0;
    auto [x, fval, flag, out] = optim::fzero<4>(f, iv);
    EXPECT_NEAR(x.toScalar(), std::sqrt(2.0), 1e-12);
    EXPECT_NEAR(fval.toScalar(), 0.0, 1e-12);
    EXPECT_EQ(flag.toScalar(), 1.0);
    EXPECT_EQ(out.field("algorithm").toString(), "fzero");
}

TEST(OptimCppApi, FminbndAndFminsearchFnHandle)
{
    auto g = [](keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr) {
        const keel::f64 x = args[0].toScalar();
        outs[0] = Value::scalar((x - 3.0) * (x - 3.0) + 1.5, mr);
    };
    auto [xm, fm, flag] = optim::fminbnd<3>(g, Value::scalar(0.0), Value::scalar(10.0), Value::scalar(1e-10));
    EXPECT_NEAR(xm.toScalar(), 3.0, 1e-8);
    EXPECT_NEAR(fm.toScalar(), 1.5, 1e-12);
    EXPECT_EQ(flag.toScalar(), 1.0);

    auto h = [](keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr) {
        const keel::f64 *v = args[0].doubleData();
        const keel::f64 dx = v[0] - 2.0;
        const keel::f64 dy = v[1] + 5.0;
        outs[0] = Value::scalar(dx * dx + dy * dy, mr);
    };
    Value x0 = Value::matrix(1, 2, ValueType::DOUBLE);
    x0.doubleDataMut()[0] = 0.0;
    x0.doubleDataMut()[1] = 0.0;
    Value best = optim::fminsearch(h, x0, Value::scalar(1e-8));
    EXPECT_EQ(best.dims().rows(), 1u);
    EXPECT_EQ(best.dims().cols(), 2u);
    EXPECT_NEAR(best.doubleData()[0], 2.0, 1e-5);
    EXPECT_NEAR(best.doubleData()[1], -5.0, 1e-5);
}

TEST(OptimCppApi, InstallAndTrailingExtraArgs)
{
    MockOptimContext ctx;
    optim::install(ctx);
    EXPECT_NE(ctx.findFn("fzero"), nullptr);
    EXPECT_NE(ctx.findFn("fminbnd"), nullptr);
    EXPECT_NE(ctx.findFn("fminsearch"), nullptr);
    EXPECT_NE(ctx.findFn("optimset"), nullptr);
    EXPECT_NE(ctx.findFn("optimget"), nullptr);
    EXPECT_NE(ctx.findFn("optimoptions"), nullptr);

    Value outs[2];
    Value extra[2] = { Value::scalar(3.5), Value::scalar(2.0) };
    Value fakeFn = Value::fromString("quad_shift");
    // Plugin handle dispatch validates isFuncHandle() on runtime Value arguments:
    EXPECT_THROW(optim::fminbnd(fakeFn, Value::scalar(0.0), Value::scalar(10.0),
                                Value::Empty, keel::ArrayRef<Value>(extra, 2), &ctx,
                                keel::MutArrayRef<Value>(outs, 2)), Error);
    EXPECT_THROW(optim::fzero(fakeFn, Value::scalar(1.0), Value::Empty, {},
                              static_cast<PluginContext *>(nullptr),
                              keel::MutArrayRef<Value>(outs, 1)), Error);
}

} // namespace
