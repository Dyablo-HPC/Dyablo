#pragma once

namespace dyablo {

template <typename T, typename... Ts> 
KOKKOS_INLINE_FUNCTION
static constexpr Kokkos::Array<T, sizeof...(Ts)> kokkos_array(const Ts... vals) 
{
  return Kokkos::Array<T, sizeof...(Ts)>{static_cast<T>(vals)...};
}

enum KernelMode {
  UNIFORM,
  AMR,
  AMR_CORRECTION,
  COUNT
};

enum class Target {
  LEAVES,
  INTERMEDIATES,
  BOTH,
  GHOST_LEAVES,
  GHOST_INTERMEDIATES,
  BOTH_GHOSTS,
  ALL_LEAVES,
  ALL_INTERMEDIATES,
  ALL,
};


enum class Cycle { V, F, W, COUNT }; // Add K later?
enum class MgGrid { COARSE, AMR, COUNT };

template<Cycle C>
struct CyclePolicy;
template<>
struct CyclePolicy<Cycle::V>
{
  static constexpr std::array<Cycle, 1> next = { Cycle::V };
};
template<>
struct CyclePolicy<Cycle::F>
{
  static constexpr std::array<Cycle, 2> next = { Cycle::F, Cycle::V };
};
template<>
struct CyclePolicy<Cycle::W>
{
  static constexpr std::array<Cycle, 2> next = { Cycle::W, Cycle::W };
};

struct TargetSelector 
{
    static constexpr Target fine    = Target::BOTH;
    static constexpr Target coarser = Target::INTERMEDIATES;
};

template<MgGrid grid>
struct KernelSelector;

template<>
struct KernelSelector<MgGrid::COARSE> 
{
    static constexpr KernelMode fine   = KernelMode::UNIFORM;
    static constexpr KernelMode coarser = KernelMode::UNIFORM;
};

template<>
struct KernelSelector<MgGrid::AMR> 
{
    static constexpr KernelMode fine   = KernelMode::AMR;
    static constexpr KernelMode coarser = KernelMode::AMR_CORRECTION;
};

enum VarIndex_MG
{
  Irho, Igx, Igy, Igz, Iphi,
  Ifield, Isolution, Irhs, Iresidual, Imask, Iphix, Iphiy, Iphiz,
};

} // namespace dyablo
