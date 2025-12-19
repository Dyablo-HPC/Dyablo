#pragma once

namespace dyablo {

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


enum class Cycle { V, F, W, COUNT };
enum class MgGrid { COARSE, AMR, COUNT };

template<Cycle C>
struct CyclePolicy;
template<>
struct CyclePolicy<Cycle::V>
{
  static constexpr int passes = 1;
  static constexpr Cycle next[1] = { Cycle::V };
};
template<>
struct CyclePolicy<Cycle::F>
{
  static constexpr int passes = 2;
  static constexpr Cycle next[2] = { Cycle::F, Cycle::V };
};
template<>
struct CyclePolicy<Cycle::W>
{
  static constexpr int passes = 2;
  static constexpr Cycle next[2] = { Cycle::W, Cycle::W };
};

struct TargetSelector {
    static constexpr Target fine    = Target::BOTH;
    static constexpr Target coarser = Target::INTERMEDIATES;
};

template<MgGrid grid>
struct KernelSelector;

template<>
struct KernelSelector<MgGrid::COARSE> {
    static constexpr KernelMode fine   = KernelMode::UNIFORM;
    static constexpr KernelMode coarser = KernelMode::UNIFORM;
};

template<>
struct KernelSelector<MgGrid::AMR> {
    static constexpr KernelMode fine   = KernelMode::AMR;
    static constexpr KernelMode coarser = KernelMode::AMR_CORRECTION;
};

enum VarIndex_MG
{
  Irho, Igx, Igy, Igz, Iphi,
  Ifield, Isolution, Irhs, Iresidual, Imask, Iphix, Iphiy, Iphiz,
};

} // namespace dyablo
