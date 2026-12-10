# The device code of the fixed-point adjoint and HVP on a real device (V100 job): the checks of validate_fixedpoint_gpu_cpu.jl and validate_fixedpoint_hvp_gpu_cpu.jl with the real CUDA and
# JACC arrays in place of the serial stand-ins. For each named case and each regime, the device result equals the CPU fixed-point result and reports the same fp_info.
#   julia validate_fixedpoint_device.jl [kernel names]       (needs CUDA.jl and JACC.jl with the CUDA backend; the cluster driver cluster/fp_device_driver.jl runs it)
using CUDA, JACC
@assert CUDA.functional() "no CUDA device"
# the stand-in files are not loaded: the real env takes their place
scc_env = nothing; spj_env = nothing
isdefined(@__MODULE__, :STADE) || include(joinpath(dirname(@__DIR__), "src", "STADE.jl"))
isdefined(@__MODULE__, :fpv_cases) || include(joinpath(@__DIR__, "validate_fixedpoint.jl"))
include(joinpath(@__DIR__, "validate_fixedpoint_gpu_cpu.jl"))
include(joinpath(@__DIR__, "validate_fixedpoint_hvp_gpu_cpu.jl"))

function validate_fixedpoint_device(only::Vector{String} = String[])
    envs = (("cuda", () -> sg_cuda_env()), ("jacc", () -> sg_jacc_env()))
    println("device: ", CUDA.name(CUDA.device()), "   JACC array type: ", typeof(JACC.array(zeros(2))))
    @assert JACC.array(zeros(2)) isa CUDA.CuArray "JACC runs on the host: set the CUDA backend"
    ok1 = validate_fixedpoint_gpu_cpu(; only = only, envs = envs)
    ok2 = validate_fixedpoint_hvp_gpu_cpu(; only = only, envs = envs)
    println("validate_fixedpoint_device: adjoint ", ok1 ? "ok" : "FAIL", ", hvp ", ok2 ? "ok" : "FAIL")
    return ok1 && ok2
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(validate_fixedpoint_device(String[a for a in ARGS if !startswith(a, "--")]) ? 0 : 1)
end
