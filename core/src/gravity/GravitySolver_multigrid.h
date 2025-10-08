#pragma once

#include <memory>

#include "kokkos_shared.h"
#include "FieldManager.h"
#include "amr/LightOctree.h"
#include "gravity/GravitySolver_base.h"
#include "mpi/GhostCommunicator.h"
#include "Multigrid.h"



class Timers;
class ConfigMap;

namespace dyablo {

/**
 * @brief Class solving the poisson equation for gravity using
 * a multigrid scheme 
 */


class GravitySolver_multigrid : public GravitySolver{
public: 
  using level_t = uint8_t;
  using Shape_t = UserData_fields::FieldView_t::Shape_t;

  GravitySolver_multigrid(
                ConfigMap& configMap,
                ForeachCell& foreach_cell,
                Timers& timers );
  ~GravitySolver_multigrid();
  void update_gravity_field( UserData& U, ScalarSimulationData& scalar_data);

  void find_max_level();
  // MPI
  GhostCommPair make_ghost_comms();
  template <Target target, class GhostComm > void exchange_ghosts_at_level(UserData& U_, const uint8_t level, const std::vector< std::string >& exchange_vars, GhostComm& ghost_comm);
  template <Target target, class GhostComm > void reduce_ghosts_at_level(UserData& U_, const uint8_t level, const std::vector< std::string >& exchange_vars, GhostComm& ghost_comm); 
  static real_t MPI_Allreduce_scalar( real_t local_v );
  static uint32_t MPI_Allreduce_int_max( uint32_t local_v );
  template< typename T, size_t N > void reduce_nonMPI_levels(const level_t first_mpi_multigrid_level, const Kokkos::Array<T, N>& iFields);
  
  // Octants per level
  void count_octants_per_level(const LightOctree& lmesh);
  void sort_octants_per_level(const LightOctree& lmesh);
  template <Target target> const Kokkos::View<uint32_t*> get_subview_octs(const level_t level) const;
  template <Target target> const Kokkos::View<uint32_t*> get_subview_octs(const level_t level_min, const level_t level_max) const;

  // Mesh
  void create_intermediates( AMRmesh& amr_mesh );
  template<size_t N> KOKKOS_INLINE_FUNCTION static void accumulate_up_tree(const UserData_fields::FieldAccessor& U, ForeachCell::CellIndex& iCell, const Shape_t& iter_space, const level_t level_stop, const level_t level_start, const Kokkos::Array<real_t, N>& factor_init, const real_t factor_decay, const Kokkos::Array<int, N>& iFields);
  template< Target target, typename Integer_t, size_t N > void restriction_from_children(const level_t level_stop, const level_t level_start, const Kokkos::Array<Integer_t, N>& iFields_children, const Kokkos::Array<Integer_t, N>& iFields_parents);
  template <Target target, typename T, size_t N> void copy_multigrid_fields(const level_t level_min, const level_t level_max, const Kokkos::Array<T, N>& iFields_src, const Kokkos::Array<T, N>& iFields_dst);
  template <Target target, typename Integer_t, typename Real_t, size_t N> void fill_multigrid_fields(const level_t min_level, const level_t max_level, const Kokkos::Array<Integer_t, N>& iFields, const Kokkos::Array<Real_t, N>& values);
  void gradient_3pt();
  void gradient_5pt();
  void gradient_7pt();

  // Multigrid 

  void rearrange_octants_per_level( const LightOctree& lmesh );

  // Laplacian needed
  void initialise_solution(UserData& U_, const GhostCommPair& ghost_comms, ScalarSimulationData& scalar_data);
  void initialise_rhs(UserData& U_, const GhostCommPair& ghost_comms, ScalarSimulationData& scalar_data);
  void operator_amr_finest(const level_t level);
  void operator_uniform(const level_t level);
  void operator_intermediate_amr_correction(const level_t level);  
  template <Target target> void initialise_lhs_from_rhs(const level_t level);
  void residual_amr_finest(const level_t level);
  template <Target target> void residual_uniform(const level_t level);
  void residual_intermediate_amr_correction(const level_t level); 
  void smoothing_intermediate_amr_correction(UserData& U_, const uint32_t nIterations, const level_t level, const GhostCommunicator& ghost_comm_minimal);
  template <Target target> void smoothing_uniform(UserData& U_, const uint32_t nIterations, const level_t level, const GhostCommunicator& ghost_comm_minimal);                 
  void smoothing_amr_finest(UserData& U_, const uint32_t nIterations, const level_t level, const GhostCommunicator& ghost_comm_minimal);


  template <typename Array_t> KOKKOS_INLINE_FUNCTION static real_t operator_uniform_kernel(const Array_t& U, const Array_t& Uintermediate, const level_t level, const ForeachCell::CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Shape_t& iter_space, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition); 
  template <typename Array_t> KOKKOS_INLINE_FUNCTION static real_t operator_leaves_amr_kernel(const Array_t& U, const Array_t& Uintermediate, const level_t level, const ForeachCell::CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Shape_t& iter_space, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition); 
  template <typename Array_t> KOKKOS_INLINE_FUNCTION static real_t operator_intermediate_amr_correction_kernel(const Array_t& Uintermediate, const level_t level, const ForeachCell::CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Shape_t& iter_space, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition, const real_t mask); 
  template <typename Array_t> KOKKOS_INLINE_FUNCTION static real_t update_uniform_kernel(const Array_t& U, const Array_t& Uintermediate, const level_t level, const CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Shape_t& iter_space, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition);
  template <typename Array_t> KOKKOS_INLINE_FUNCTION static real_t update_leaves_amr_kernel(const Array_t& U, const Array_t& Uintermediate, const level_t level, const CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Shape_t& iter_space, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition);
  template <typename Array_t> KOKKOS_INLINE_FUNCTION static real_t update_intermediate_amr_correction_kernel(const Array_t& Uintermediate, const level_t level, const CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Shape_t& iter_space, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition, const real_t mask);
  // Laplacian internal
  template<typename Array_t> KOKKOS_INLINE_FUNCTION static real_t get_field_value(const Array_t& U, const Array_t& Uintermediate, const CellIndex& iCell, const VarIndex var_index);
  KOKKOS_INLINE_FUNCTION static real_t b(const UserData::FieldAccessor& Uin, const ForeachCell::CellIndex& iCell_Uin, real_t rho_mean, real_t four_Pi_G);
  template< bool is_red > void gauss_seidel_intermediate_amr_correction_rb(const level_t level); 
  template< bool is_red > void gauss_seidel_leaves_amr_finest_rb(const level_t level); 
  template< bool is_red > void gauss_seidel_leaves_uniform_rb(const level_t level);
  template< bool is_red > void gauss_seidel_intermediate_rb(const level_t level);
  template< typename Array_t > KOKKOS_INLINE_FUNCTION static void gauss_seidel_intermediate_amr_correction(Array_t& Uintermediate, const level_t level, const ForeachCell::CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition); 
  template< typename Array_t > KOKKOS_INLINE_FUNCTION static void gauss_seidel_leaves_amr_finest(Array_t& U, Array_t& Uintermediate, const level_t level, const ForeachCell::CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition); 
  template< typename Array_t > KOKKOS_INLINE_FUNCTION static void gauss_seidel_leaves_uniform(Array_t& U, Array_t& Uintermediate, const level_t level, const ForeachCell::CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition);
  template< typename Array_t > KOKKOS_INLINE_FUNCTION static void gauss_seidel_intermediate(Array_t& U, Array_t& Uintermediate, const level_t level, const ForeachCell::CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition); 
  struct Data;
private:
  std::shared_ptr<Data> pdata;
  friend class Multigrid<GravitySolver_multigrid>;
};

} //namespace dyablo 
