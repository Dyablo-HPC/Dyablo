#pragma once

namespace dyablo {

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

} // namespace dyablo
