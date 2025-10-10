#pragma once

namespace dyablo {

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

enum KernelMode {
  UNIFORM,
  AMR_FINEST,
  INTERMEDIATE_CORRECTION,
  COUNT
};

enum VarIndex_MG
{
  Irho, Igx, Igy, Igz, Iphi,
  Ifield, Isolution, Irhs, Iresidual, Imask, Iphix, Iphiy, Iphiz,
};

struct GhostCommPair {
    GhostCommunicator minimal;
    GhostCommunicator blockwide;
};

} // namespace dyablo
