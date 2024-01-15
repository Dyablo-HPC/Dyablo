#pragma once

#include "real_type.h"
#include "kokkos_shared.h"
#include "State_Ops.h"

namespace dyablo {

/**
 * @brief Structure holding conservative radiative-hydrodynamics variables
 **/ 
struct ConsRHDState {

  enum VarIndex : dyablo::VarIndex
  {
    Irho,
    Ie_tot,
    Irho_vx,
    Irho_vy,
    Irho_vz,
    IDR, 
    IUR,
    IVR,
    IWR,
    IXE
  };  

  static std::vector<UserData::FieldAccessor::FieldInfo> getFieldsInfo()
  {
    return  { {"rho",    VarIndex::Irho}, 
              {"e_tot",  VarIndex::Ie_tot},
              {"rho_vx",  VarIndex::Irho_vx},
              {"rho_vy",  VarIndex::Irho_vy},
              {"rho_vz",  VarIndex::Irho_vz},
              {"e_rad",  VarIndex::IDR},
              {"fx_rad", VarIndex::IUR},
              {"fy_rad", VarIndex::IVR},
              {"fz_rad", VarIndex::IWR},
              {"xe", VarIndex::IXE}
    };
  }

  static FieldManager getFieldManager()
  {
    return FieldManager( {
      VarIndex::Irho, 
      VarIndex::Ie_tot, 
      VarIndex::Irho_vx, 
      VarIndex::Irho_vy, 
      VarIndex::Irho_vz, 
      VarIndex::IDR, 
      VarIndex::IUR, 
      VarIndex::IVR,
      VarIndex::IWR,
      VarIndex::IXE
    } );
  }

  real_t rho = 0;
  real_t e_tot = 0;
  real_t rho_u = 0;
  real_t rho_v = 0;
  real_t rho_w = 0;
  real_t e_rad = 0;
  real_t fx_rad = 0;
  real_t fy_rad = 0;
  real_t fz_rad = 0;
  real_t xe=0;
};

DECLARE_STATE_TYPE( ConsRHDState, 10 );
DECLARE_STATE_GET( ConsRHDState, 0, rho );
DECLARE_STATE_GET( ConsRHDState, 1, e_tot );
DECLARE_STATE_GET( ConsRHDState, 2, rho_u );
DECLARE_STATE_GET( ConsRHDState, 3, rho_v );
DECLARE_STATE_GET( ConsRHDState, 4, rho_w );
DECLARE_STATE_GET( ConsRHDState, 5, e_rad );
DECLARE_STATE_GET( ConsRHDState, 6, fx_rad );
DECLARE_STATE_GET( ConsRHDState, 7, fy_rad );
DECLARE_STATE_GET( ConsRHDState, 8, fz_rad );
DECLARE_STATE_GET( ConsRHDState, 9, xe );

/**
 * @brief Structure holding primitive magneto-hydrodynamics variables
 */
struct PrimRHDState {


enum VarIndex : dyablo::VarIndex
  {
    Irho,
    Ip,
    Iu,
    Iv,
    Iw,
    IDR, 
    IUR,
    IVR,
    IWR,
    IXE
  }; 

  static std::vector<UserData::FieldAccessor::FieldInfo> getFieldsInfo()
  {
    return  { {"rho",VarIndex::Irho}, 
              {"e_tot",  VarIndex::Ip},
              {"rho_vx",  VarIndex::Iu},
              {"rho_vy",  VarIndex::Iv},
              {"rho_vz",  VarIndex::Iw},
              {"e_rad", VarIndex::IDR},
              {"fx_rad", VarIndex::IUR},
              {"fy_rad", VarIndex::IVR},
              {"fz_rad", VarIndex::IWR},
              {"xe", VarIndex::IXE}
    };
  }

  static FieldManager getFieldManager()
  {
    return FieldManager( {
      VarIndex::Irho, 
      VarIndex::Ip, 
      VarIndex::Iu, 
      VarIndex::Iv, 
      VarIndex::Iw, 
      VarIndex::IDR, 
      VarIndex::IUR, 
      VarIndex::IVR,
      VarIndex::IWR,
      VarIndex::IXE
    } );
  }


  real_t rho = 0;
  real_t p = 0;
  real_t u = 0;
  real_t v = 0;
  real_t w = 0;
  real_t e_rad = 0;
  real_t fx_rad = 0;
  real_t fy_rad = 0;
  real_t fz_rad = 0;
  real_t xe =0;
};

DECLARE_STATE_TYPE( PrimRHDState, 10 );
DECLARE_STATE_GET( PrimRHDState, 0, rho );
DECLARE_STATE_GET( PrimRHDState, 1, p );
DECLARE_STATE_GET( PrimRHDState, 2, u );
DECLARE_STATE_GET( PrimRHDState, 3, v );
DECLARE_STATE_GET( PrimRHDState, 4, w );
DECLARE_STATE_GET( PrimRHDState, 5, e_rad );
DECLARE_STATE_GET( PrimRHDState, 6, fx_rad );
DECLARE_STATE_GET( PrimRHDState, 7, fy_rad );
DECLARE_STATE_GET( PrimRHDState, 8, fz_rad );
DECLARE_STATE_GET( PrimRHDState, 9, xe );




/**
 * @brief Structure grouping the primitive and conservative RHD state as well
 *        as information on the number of fields to store per state
 */
struct RHDState {
  using PrimState = PrimRHDState;
  using ConsState = ConsRHDState;
  static constexpr size_t N = 10;
};

/**
* @brief Returns a conservative state at a given cell index in an array
* 
* @tparam ndim the number of dimensions
* @tparam Array_t the type of array where we are looking up
* @tparam CellIndex the type of cell index used

* @param U the array in which we are getting the state
* @param iCell the index of the cell 
* @return the hydro state at position iCell in U
*/
template< int ndim, 
          typename Array_t, 
          typename CellIndex >
KOKKOS_INLINE_FUNCTION
void getConservativeState( const Array_t& U, const CellIndex& iCell, ConsRHDState &res )
{
  res.rho   = U.at(iCell, ConsRHDState::VarIndex::Irho);
  res.e_tot = U.at(iCell, ConsRHDState::VarIndex::Ie_tot);
  res.rho_u = U.at(iCell, ConsRHDState::VarIndex::Irho_vx);
  res.rho_v = U.at(iCell, ConsRHDState::VarIndex::Irho_vy);
  res.rho_w = (ndim == 3 ? U.at(iCell, ConsRHDState::VarIndex::Irho_vz) : 0.0);

  res.e_rad = U.at(iCell, ConsRHDState::VarIndex::IDR);
  res.fx_rad = U.at(iCell, ConsRHDState::VarIndex::IUR);
  res.fy_rad = U.at(iCell, ConsRHDState::VarIndex::IVR);
  res.fz_rad = (ndim == 3 ? U.at(iCell, ConsRHDState::VarIndex::IWR) : 0.0);

  res.xe = U.at(iCell, ConsRHDState::VarIndex::IXE);
}

/**
 * @brief Returns a primitive hydro state at a given cell index in an array
 * 
 * @tparam ndim the number of dimensions
 * @tparam Array_t the type of array where we are looking up
 * @tparam CellIndex the type of cell index used
 *
 * @param U the array in which we are getting the state
 * @param iCell the index of the cell 
 * @return the hydro state at position iCell in U
 */
template< int ndim,
          typename Array_t, 
          typename CellIndex >
KOKKOS_INLINE_FUNCTION
void getPrimitiveState( const Array_t& U, const CellIndex& iCell, PrimRHDState &res )
{
  res.rho = U.at(iCell, PrimRHDState::VarIndex::Irho);
  res.p   = U.at(iCell, PrimRHDState::VarIndex::Ip);
  res.u   = U.at(iCell, PrimRHDState::VarIndex::Iu);
  res.v   = U.at(iCell, PrimRHDState::VarIndex::Iv);
  res.w   = (ndim == 3 ? U.at(iCell, PrimRHDState::VarIndex::Iw) : 0.0);

  res.e_rad  = U.at(iCell, PrimRHDState::VarIndex::IDR);
  res.fx_rad  = U.at(iCell, PrimRHDState::VarIndex::IUR);
  res.fy_rad  = U.at(iCell, PrimRHDState::VarIndex::IVR);
  res.fz_rad  = (ndim == 3 ? U.at(iCell, PrimRHDState::VarIndex::IWR) : 0.0);
  res.xe = U.at(iCell, PrimRHDState::VarIndex::IXE);
}

/**
 * @brief Stores a primitive hydro state in an array
 * 
 * @tparam ndim the number of dimensions
 * @tparam Array_t the type of array in which the primitive value is stored
 * @tparam CellIndex the type of cell index used
 * 
 * @param U the array where we are storing the state
 * @param iCell the index of cell
 * @param u the value to store in the array
 */
template <int ndim, typename Array_t, typename CellIndex >
KOKKOS_INLINE_FUNCTION
void setPrimitiveState( const Array_t& U, const CellIndex& iCell, PrimRHDState u) {
  U.at(iCell, PrimRHDState::VarIndex::Irho) = u.rho;
  U.at(iCell, PrimRHDState::VarIndex::Ip) = u.p;
  U.at(iCell, PrimRHDState::VarIndex::Iu) = u.u;
  U.at(iCell, PrimRHDState::VarIndex::Iv) = u.v;

  U.at(iCell, PrimRHDState::VarIndex::IDR) = u.e_rad;
  U.at(iCell, PrimRHDState::VarIndex::IUR) = u.fx_rad;
  U.at(iCell, PrimRHDState::VarIndex::IVR) = u.fy_rad;
  if (ndim == 3) {
    U.at(iCell, PrimRHDState::VarIndex::Iw) = u.w;
    U.at(iCell, PrimRHDState::VarIndex::IWR) = u.fz_rad;
  }

   U.at(iCell, PrimRHDState::VarIndex::IXE) = u.xe;
}

/**
 * @brief Stores a conservative hydro state in an array
 * 
 * @tparam ndim the number of dimensions
 * @tparam Array_t the type of array in which the primitive value is stored
 * @tparam CellIndex the type of cell index used
 * 
 * @param U the array where we are storing the state
 * @param iCell the index of cell
 * @param u the value to store in the array
 */
template <int ndim, typename Array_t, typename CellIndex >
KOKKOS_INLINE_FUNCTION
void setConservativeState( const Array_t& U, const CellIndex& iCell, ConsRHDState u) {
  U.at(iCell, ConsRHDState::VarIndex::Irho) = u.rho;
  U.at(iCell, ConsRHDState::VarIndex::Ie_tot) = u.e_tot;
  U.at(iCell, ConsRHDState::VarIndex::Irho_vx) = u.rho_u;
  U.at(iCell, ConsRHDState::VarIndex::Irho_vy) = u.rho_v;
  
  U.at(iCell, ConsRHDState::VarIndex::IDR) = u.e_rad;
  U.at(iCell, ConsRHDState::VarIndex::IUR) = u.fx_rad;
  U.at(iCell, ConsRHDState::VarIndex::IVR) = u.fy_rad;
  if (ndim == 3) {
    U.at(iCell, ConsRHDState::VarIndex::Irho_vz) = u.rho_w;
    U.at(iCell, ConsRHDState::VarIndex::IWR) = u.fz_rad;
  }

  U.at(iCell, ConsRHDState::VarIndex::IXE) = u.xe;

}

/**
 * @brief Converts from a RHD conservative state to a RHD primitive state
 * 
 * @tparam ndim the number of dimensions
 * 
 * @param U the initial conservative state
 * @param gamma0 adiabatic index
 * @return the primitive version of U
 */
template<int ndim>
KOKKOS_INLINE_FUNCTION
PrimRHDState consToPrim(const ConsRHDState &U, real_t gamma0) {
  const real_t Ek = 0.5 * (U.rho_u*U.rho_u
                          +U.rho_v*U.rho_v
                          +(ndim == 3 ? U.rho_w*U.rho_w : 0.0))/U.rho;

  const real_t p = (U.e_tot - Ek) * (gamma0-1.0);
  return {U.rho, 
          p, 
          U.rho_u/U.rho, 
          U.rho_v/U.rho, 
          (ndim == 3 ? U.rho_w/U.rho : 0.0),
          U.e_rad,
          U.fx_rad,
          U.fy_rad,
          (ndim == 3 ? U.fz_rad : 0.0),
          U.xe
          };
}

/**
 * @brief Converts from a RHD primitive state to a RHD conservative state
 * 
 * @tparam ndim the number of dimensions
 * 
 * @param Q the initial primitive state
 * @param gamma0 adiabatic index
 * @return the conservative version of Q
 */
template<int ndim>
KOKKOS_INLINE_FUNCTION
ConsRHDState primToCons(const PrimRHDState &Q, real_t gamma0) {
  const real_t Ek = 0.5 * Q.rho * (Q.u*Q.u
                                  +Q.v*Q.v
                                  +(ndim == 3 ? Q.w*Q.w : 0.0));
                                  
  const real_t E  = Ek + Q.p / (gamma0-1.0);
  return {Q.rho, 
          E, 
          Q.rho*Q.u, 
          Q.rho*Q.v, 
          (ndim ==3 ? Q.rho*Q.w : 0.0),
	        Q.e_rad,
          Q.fx_rad,
          Q.fy_rad,
          (ndim == 3 ? Q.fz_rad : 0.0),
          Q.xe
          };
}

/**
 * @brief Swaps a component in velocity and magnetic field with the X component. 
 *        The Riemann problem is always solved by considering an interface on the 
 *        X-axis. So when solving it for other components, those should be swapped 
 *        before and after solving the Riemann problem.
 *  
 * @param Q (IN/OUT) the primitive RHD state to modify
 * @param comp the component to swap with X
 */
KOKKOS_INLINE_FUNCTION
PrimRHDState swapComponents(const PrimRHDState &q, ComponentIndex3D comp) {
  switch( comp )
  {
    case IX:
      return q;
    case IY:
      return PrimRHDState{q.rho, q.p, q.v, q.u, q.w, q.e_rad,q.fy_rad, q.fx_rad, q.fz_rad, q.xe};
    case IZ:
      return PrimRHDState{q.rho, q.p, q.w, q.v, q.u, q.e_rad,q.fz_rad, q.fy_rad, q.fx_rad, q.xe};
    default:
      assert(false);
      return PrimRHDState{};
  }
}

/**
 * @brief Swaps a component in velocity and magnetic field with the X component. 
 *        The Riemann problem is always solved by considering an interface on the 
 *        X-axis. So when solving it for other components, those should be swapped 
 *        before and after solving the Riemann problem.
 *  
 * @param Q (IN/OUT) the primitive RHD state to modify
 * @param comp the component to swap with X
 */
KOKKOS_INLINE_FUNCTION
ConsRHDState swapComponents(const ConsRHDState &u, ComponentIndex3D comp) {
  switch( comp )
  {
    case IX:
      return u;
    case IY:
      return ConsRHDState{u.rho, u.e_tot, u.rho_v, u.rho_u, u.rho_w, u.e_rad,u.fy_rad, u.fx_rad, u.fz_rad, u.xe};
    case IZ:
      return ConsRHDState{u.rho, u.e_tot, u.rho_w, u.rho_v, u.rho_u, u.e_rad,u.fz_rad, u.fy_rad, u.fx_rad, u.xe};
    default:
      assert(false);
      return ConsRHDState{};
  }
}
} // namespace dyablo

