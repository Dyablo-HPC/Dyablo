#include "GravitySolver_cg.h"

#include "utils/monitoring/Timers.h"
#include "mpi/GhostCommunicator.h"
#include "foreach_cell/ForeachCell_utils.h"
#include <mpi.h>
#include "user_data/FieldAccessor.h"

namespace dyablo { 

/**
 * @brief Structure storing all the necessary information for the 
 * resolution of the conjugate gradient
 **/
struct GravitySolver_cg::Data{
  ForeachCell& foreach_cell;
  
  Timers& timers;  

  real_t xmin, ymin, zmin;
  real_t xmax, ymax, zmax;

  Kokkos::Array<BoundaryConditionType, 3> boundarycondition;

  bool cosmo_run;
  real_t four_Pi_G_physical;
  real_t CG_eps;
  bool print_cg_iter;
};

GravitySolver_cg::GravitySolver_cg(
  ConfigMap& configMap,
  ForeachCell& foreach_cell,
  Timers& timers )
 : pdata(new Data
    {
      foreach_cell,
      timers,
      configMap.getValue<real_t>("mesh", "xmin", 0.0),
      configMap.getValue<real_t>("mesh", "ymin", 0.0),
      configMap.getValue<real_t>("mesh", "zmin", 0.0),
      configMap.getValue<real_t>("mesh", "xmax", 1.0),
      configMap.getValue<real_t>("mesh", "ymax", 1.0),
      configMap.getValue<real_t>("mesh", "zmax", 1.0),
      {
        configMap.getValue<BoundaryConditionType>("mesh","boundary_type_xmin", BC_ABSORBING),
        configMap.getValue<BoundaryConditionType>("mesh","boundary_type_ymin", BC_ABSORBING),
        configMap.getValue<BoundaryConditionType>("mesh","boundary_type_zmin", BC_ABSORBING)
      },
      configMap.getValue<bool>("cosmology", "active", false),
      -1.0, // gravity_constant 4*Pi*G, defined later
      configMap.getValue<real_t>("gravity", "CG_eps", 1E-3),  // target ||r||/||b|| for conjugate gradient
      configMap.getValue<bool>("gravity", "print_cg_iter", false) 
    })
{
  int ndim = configMap.getValue<int>("mesh", "ndim", 3);
  pdata->four_Pi_G_physical = configMap.getValue<real_t>("gravity", "4_Pi_G", 1.0);
  
  DYABLO_ASSERT_HOST_RELEASE( ndim == 3, "GravitySolver_cg can only run in 3D" )
  
  [[maybe_unused]] GravityType gtype = configMap.getValue<GravityType>("gravity", "gravity_type", GRAVITY_FIELD);
  DYABLO_ASSERT_HOST_RELEASE( gtype == GRAVITY_FIELD, "GravitySolver_cg must have gravity_type=field" );
}

GravitySolver_cg::~GravitySolver_cg()
{}

namespace{

using GlobalArray = typename ForeachCell::CellArray_global;
using CellIndex = typename ForeachCell::CellIndex;


/**
 * @brief Method returning the value of a given cell.
 * 
 * If the cell index is pointing to a neighbor, then averaging is applied 
 * to the smaller neighbors
 * 
 * @param U[in]: The data to read from
 * @param iCell_U[in]: cell index where the data should be read
 * @param var[in]: variable to read in U
 * @param offset[in]: offset applied prior to calling the method to get iCell_U
 * @return the value of the variable at iCell_U 
*/
template< typename Array_t, typename SearchMode_t >
KOKKOS_INLINE_FUNCTION
real_t get_value(const Array_t& U, const CellIndex& iCell_U, VarIndex var, const CellIndex::offset_t& offset, const SearchMode_t& search_mode)
{
  constexpr int ndim = 3;
  if( iCell_U.is_boundary() )
  {
    return 0; 
    // TODO : When using non-zero fixed value boundary conditions, use value when computing Ax_0 but 0 when computing Ap
  }  
  
  else if( iCell_U.level_diff() >= 0 )
  {
    return U.at(iCell_U, var);
  }
  else
  {
    real_t sum = 0;
    int nbCells =
    foreach_smaller_neighbor_scattered(
      ndim, iCell_U, offset, search_mode.getLightOctree(),
      [&](const ForeachCell::CellIndex& iCell_ghost)
    {
      sum += U.at(iCell_ghost, var);
    });
    return sum/nbCells;
  } 
}

/**
 * @brief Matrix-free calculation of Ax
 * 
 * @param GCdata[in]: data linked to the conjugate gradient solver
 * @param iCell_CGdata[in]: cell index pointing to the position in the array where to compute the matrix product
 * @param var[in]: Varindex indicating which variable we are considering
 * @param dx[in]: cell size along x
 * @param dy[in]: cell size along y 
 * @param dz[in]: cell size along z
 * @param boundarycondition[in]: boundary conditions to apply outside of the domain
 * @return the value of (Ax)_i with i being the value of iCell_CGdata
 */
template< typename Array_t, typename SearchMode_t >
KOKKOS_INLINE_FUNCTION
real_t matprod(const Array_t& GCdata, const SearchMode_t& search_neighbor, const CellIndex& iCell_CGdata, VarIndex var, real_t dx, real_t dy, real_t dz, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition)
{
  //constexpr int ndim = 3;

  Kokkos::Array<real_t, 3> ddir { dx, dy, dz };

  real_t res = 0;
  for( ComponentIndex3D dir : {IX,IY,IZ} )
  {
    CellIndex::offset_t off_L{}; off_L[dir] = -1;
    CellIndex::offset_t off_R{}; off_R[dir] = +1;
    CellIndex iCell_L = iCell_CGdata.getNeighbor(off_L, search_neighbor);
    CellIndex iCell_R = iCell_CGdata.getNeighbor(off_R, search_neighbor);
    real_t S = (dx*dy*dz)/ddir[dir];

    real_t hl = ddir[dir];
    real_t hr = ddir[dir];  
    if( iCell_L.level_diff()==-1 ) hl *= 0.75; 
    if( iCell_R.level_diff()==-1 ) hr *= 0.75;
    if( iCell_L.level_diff()==1 ) hl *= 1.5; 
    if( iCell_R.level_diff()==1 ) hr *= 1.5;

    real_t dvar_L = S*( GCdata.at(iCell_CGdata, var) - get_value( GCdata, iCell_L, var, off_L, search_neighbor  ) )/hl;
    real_t dvar_R = S*( get_value( GCdata, iCell_R, var, off_R, search_neighbor ) - GCdata.at(iCell_CGdata, var) )/hr;
    
    if( boundarycondition[dir] == BC_ABSORBING && iCell_L.is_boundary() ) dvar_L = 0;
    if( boundarycondition[dir] == BC_ABSORBING && iCell_R.is_boundary() ) dvar_R = 0;
    
    res += (dvar_R - dvar_L);
  }
  return -res;
}

/**
 * @brief Aii term of the Laplacian for preconditioning
 * 
 * @param GCdata[in]: data linked to the conjugate gradient solver (not used)
 * @param iCell_CGdata[in]: cell index pointing to the position in the array where to compute the matrix product (not used)
 * @param var[in]: Varindex indicating which variable we are considering (not used)
 * @param dx[in]: cell size along x
 * @param dy[in]: cell size along y 
 * @param dz[in]: cell size along z
 * @param boundarycondition[in]: boundary conditions to apply outside of the domain (not used)
 * @return the value of A_ii with i being the value of iCell_CGdata
 */
KOKKOS_INLINE_FUNCTION
real_t Aii(const UserData::FieldAccessor& GCdata, const CellIndex& iCell_CGdata, real_t dx, real_t dy, real_t dz, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition)
{
  return (dx*dy*dz)*(2/(dx*dx)+2/(dy*dy)+2/(dz*dz));
}

enum VarIndex_Uin {Irho_Uin, Igphi_Uin};

/**
 * @brief Right hand term of the poisson equation in the non-cosmo case
 * 
 * The right handside of the Poisson equation for gravity in non-cosmological case
 * is 4*pi*G*rho
 * 
 * @param Uin[in]: Array to read the density from
 * @param iCell_Uin[in]: cell index where to read the density
 * @param rho_mean[in]: average value of rho in the box for periodic cases
 * @param four_Pi_G[in]: value of four*pi*G
 * @param size[in]: sizes of the cell at iCell_Uin
 */
KOKKOS_INLINE_FUNCTION
real_t b(const UserData::FieldAccessor& Uin, const CellIndex& iCell_Uin, real_t rho_mean, real_t four_Pi_G, ForeachCell::CellMetaData::pos_t size)
{
  return -four_Pi_G*(Uin.at(iCell_Uin, Irho_Uin)-rho_mean)*size[IX]*size[IY]*size[IZ];
}


real_t MPI_Allreduce_scalar( real_t local_v )
{
  real_t res;
  MPI_Allreduce( &local_v, &res, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
  return res;
}


} // namespace

/**
 * @brief Solves the Poisson equation and updates the gravity field
 * 
 * @param U[inout]: UserData structure to update
 * @param scalar_data[in]: ScalarSimulationData structure
*/
void GravitySolver_cg::update_gravity_field( UserData& U, ScalarSimulationData& scalar_data )
{
  uint32_t ndim = pdata->foreach_cell.getDim();
  ForeachCell& foreach_cell = pdata->foreach_cell;
  real_t xmin = pdata->xmin, ymin = pdata->ymin, zmin = pdata->zmin;
  real_t xmax = pdata->xmax, ymax = pdata->ymax, zmax = pdata->zmax;
  Kokkos::Array<BoundaryConditionType, 3> boundarycondition = pdata->boundarycondition;
  int ghost_count = 1; 
  GhostCommunicator ghost_comm(foreach_cell.get_amr_mesh(), U.getShape(), ghost_count );

  real_t eps = pdata->CG_eps;

  // Temporary fields
  enum VarIndex_CG_tmp {CG_IP, CG_IR, CG_PHI, COUNT};
  auto CGdata_tmp = U.new_temporary_fields( "CGdata", VarIndex_CG_tmp::COUNT );

  UserData::FieldAccessor Uin = U.getAccessor( {{"rho", Irho_Uin}, {"gphi", Igphi_Uin}} );
  UserData::FieldAccessor CGdata = CGdata_tmp.getAccessor();

  ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();

  pdata->timers.get("GravitySolver_cg").start();

  real_t rho_mean = 0;
  foreach_cell.reduce_cell( "Gravity_cg::rho_mean", CGdata.getShape(),
    KOKKOS_LAMBDA(const CellIndex& iCell_CGdata, real_t& update_rhomean)
  {
    ForeachCell::CellMetaData::pos_t size = cells.getCellSize(iCell_CGdata);
    real_t rhoi = Uin.at(iCell_CGdata, Irho_Uin);
    update_rhomean += rhoi*size[IX]*size[IY]*size[IZ];
  }, Kokkos::Sum<real_t>(rho_mean) );
  real_t Vtot = (xmax-xmin)*(ymax-ymin)*(zmax-zmin);
  rho_mean = MPI_Allreduce_scalar(rho_mean)/Vtot;

  bool cosmo_run = pdata->cosmo_run;
  real_t aexp = 1.0;
  if( cosmo_run )
    aexp = scalar_data.get<real_t>("aexp");
  real_t four_Pi_G = Units::physical_to_supercomoving<decltype(Units::NEWTON_G())>(pdata->four_Pi_G_physical, aexp);  

  // Compute initial residual
  real_t R=0, B=0, r_dot_z=0;
  foreach_cell.reduce_cell( "Gravity_cg::init_gc", CGdata.getShape(), 
    KOKKOS_LAMBDA(const CellIndex& iCell_CGdata, real_t& update_r, real_t& update_b, real_t& update_r_dot_z )
  {
    ForeachCell::SearchMode_neighbor search_neighbor( cells.getLightOctree(), ForeachCell::SearchMode_neighbor::CLOSEST );

    // Get gravity potential from last iteration as approximate solution
    CGdata.at(iCell_CGdata, CG_PHI) = Uin.at(iCell_CGdata, Igphi_Uin);
    auto cell_size = cells.getCellSize(iCell_CGdata);
    real_t bi = b(Uin, iCell_CGdata, rho_mean, four_Pi_G, cell_size);

    real_t r = bi - matprod(Uin, search_neighbor, iCell_CGdata, Igphi_Uin, cell_size[IX], cell_size[IY], cell_size[IZ], boundarycondition);
    CGdata.at(iCell_CGdata, CG_IR) = r; // r = b-A*x0
    real_t z = r/Aii(Uin, iCell_CGdata, cell_size[IX], cell_size[IY], cell_size[IZ], boundarycondition); // z = M^(-1)r
    //CGdata.at(iCell_CGdata, CG_IZ) = z;
    CGdata.at(iCell_CGdata, CG_IP) = z; // p <- r
    update_r += r*r ;
    update_b += bi*bi ;
    update_r_dot_z += r*z;
  }, R, B, r_dot_z );  
  R = MPI_Allreduce_scalar(R);
  B = MPI_Allreduce_scalar(B);
  r_dot_z = MPI_Allreduce_scalar(r_dot_z);
  
  if(pdata->print_cg_iter)
    std::cout << "GC : " << R << "...";
  // Conjugate gradient iteration
  int it=0;
  while( R/B > eps*eps )
  {
    it++;
    // Communicate ghosts for CG_IP
    // TODO : exchange only CG_IP
    ghost_comm.exchange_ghosts(CGdata);

    // Compute p'Ap for alpha    
    real_t pAp = 0;    
    foreach_cell.reduce_cell( "Gravity_cg::pAp", CGdata.getShape(), 
      KOKKOS_LAMBDA(const CellIndex& iCell_CGdata, real_t& pAp)
    {
      ForeachCell::SearchMode_neighbor search_neighbor( cells.getLightOctree(), ForeachCell::SearchMode_neighbor::CLOSEST );
      auto cell_size = cells.getCellSize(iCell_CGdata);

      real_t pi = CGdata.at(iCell_CGdata, CG_IP) ;
      real_t Api = matprod(CGdata, search_neighbor, iCell_CGdata, CG_IP, cell_size[IX], cell_size[IY], cell_size[IZ], boundarycondition) ;
      real_t piApi = pi*Api;
      pAp += piApi;
    }, Kokkos::Sum<real_t>(pAp));
    pAp = MPI_Allreduce_scalar(pAp);

    // Update 
    // alpha <- rz/p'Ap
    // phi   <- phi + alpha * p
    // r     <- r   - alpha * Ap
    // Rnext <- ||r||
    real_t Rnext = 0, r_dot_z_next = 0;
    foreach_cell.reduce_cell( "Gravity_cg::alpha", CGdata.getShape(), 
      KOKKOS_LAMBDA(const CellIndex& iCell_CGdata, real_t& update_Rnext, real_t& update_r_dot_z_next)
    {
      ForeachCell::SearchMode_neighbor search_neighbor( cells.getLightOctree(), ForeachCell::SearchMode_neighbor::CLOSEST );
      auto cell_size = cells.getCellSize(iCell_CGdata);
      real_t alpha = r_dot_z/pAp;
      CGdata.at(iCell_CGdata, CG_PHI) += alpha*CGdata.at(iCell_CGdata, CG_IP);
      real_t r = CGdata.at(iCell_CGdata, CG_IR) - alpha*matprod(CGdata, search_neighbor, iCell_CGdata, CG_IP, cell_size[IX], cell_size[IY], cell_size[IZ], boundarycondition);
      CGdata.at(iCell_CGdata, CG_IR) = r;
      real_t z = r/Aii(Uin, iCell_CGdata, cell_size[IX], cell_size[IY], cell_size[IZ], boundarycondition); // z = M^(-1)r
      //CGdata.at(iCell_CGdata, CG_IZ) = z;
      update_Rnext += r*r;
      update_r_dot_z_next += r * z;
    }, Rnext, r_dot_z_next);
    Rnext = MPI_Allreduce_scalar(Rnext);
    r_dot_z_next = MPI_Allreduce_scalar(r_dot_z_next);

    // Update p <- z + r_dot_z_next/r_dot_z * p
    foreach_cell.foreach_cell( "Gravity_cg::beta", CGdata.getShape(), 
      KOKKOS_LAMBDA(const CellIndex& iCell_CGdata)
    {
      auto cell_size = cells.getCellSize(iCell_CGdata);
      real_t beta = r_dot_z_next/r_dot_z;
      //real_t z = CGdata.at(iCell_CGdata, CG_IZ);
      real_t r = CGdata.at(iCell_CGdata, CG_IR);
      real_t z = r/Aii(Uin, iCell_CGdata, cell_size[IX], cell_size[IY], cell_size[IZ], boundarycondition);
      CGdata.at(iCell_CGdata, CG_IP) = z + beta * CGdata.at(iCell_CGdata, CG_IP);
    });

    R = Rnext;
    r_dot_z = r_dot_z_next;
  }
  if(pdata->print_cg_iter)
    std::cout << R << " : " << it << " iter" << std::endl;
  // Communicate ghosts for CG_PHI
  // TODO : exchange only CG_PHI 
  ghost_comm.exchange_ghosts(CGdata);

  enum VarIndex_Uout { IGX_Uout, IGY_Uout, IGZ_Uout, IGPHI_out };
  UserData::FieldAccessor Uout = U.getAccessor({ 
    {"gx", IGX_Uout},
    {"gy", IGY_Uout},
    {"gz", IGZ_Uout},
    {"gphi", IGPHI_out}
  });

  ForeachCell::SearchMode_local search_local( ForeachCell::SearchMode_local::ASSERT );

  // Update force field in U from potential
  foreach_cell.foreach_cell( "Gravity_cg::construct_force_field", Uout.getShape(), 
    KOKKOS_LAMBDA(const CellIndex& iCell_Uout)
  { 
    ForeachCell::SearchMode_neighbor search_neighbor( cells.getLightOctree(), ForeachCell::SearchMode_neighbor::CLOSEST );
    auto size = cells.getCellSize(iCell_Uout);
    CellIndex iCell_CGdata = CGdata.getShape().convert_index(iCell_Uout, search_local);

    auto gradient = [&](ComponentIndex3D dir)
    {
      real_t phi_C = CGdata.at(iCell_CGdata, CG_PHI);
      Uout.at(iCell_Uout, IGPHI_out) = phi_C;
      CellIndex::offset_t off_L = {}; off_L[dir] = -1;
      CellIndex::offset_t off_R = {}; off_R[dir] = +1;
      CellIndex iCell_L = iCell_CGdata.getNeighbor(off_L, search_neighbor);
      CellIndex iCell_R = iCell_CGdata.getNeighbor(off_R, search_neighbor);
      real_t phi_L = get_value( CGdata, iCell_L, CG_PHI, off_L, search_neighbor );
      real_t phi_R = get_value( CGdata, iCell_R, CG_PHI, off_R, search_neighbor );

      // If neighbor is bigger h (which was dx_small) becomes ( dx_small/2 + dx_big/2 = 3/2*dx_small )
      real_t hl = size[dir];
      if( iCell_L.level_diff()==1 ) hl *= 1.5;
      if( iCell_L.level_diff()==-1 ) hl *= 0.75;
      real_t hr = size[dir];
      if( iCell_R.level_diff()==1 ) hr *= 1.5;
      if( iCell_R.level_diff()==-1 ) hr *= 0.75;
      
      real_t dphi_L = (phi_L - phi_C)/hl;
      real_t dphi_R = (phi_C - phi_R)/hr;

      if( boundarycondition[dir] == BC_ABSORBING && iCell_L.is_boundary() ) dphi_L = 0;
      if( boundarycondition[dir] == BC_ABSORBING && iCell_R.is_boundary() ) dphi_R = 0;

      Kokkos::Array< VarIndex, 3 > IG = {IGX_Uout, IGY_Uout, IGZ_Uout};

      Uout.at(iCell_Uout, IG[dir]) = (dphi_L + dphi_R)/2; 
    };
    gradient(IX);
    gradient(IY);
    if(ndim==3) gradient(IZ);

  });

  pdata->timers.get("GravitySolver_cg").stop();
}

}// namespace dyablo

FACTORY_REGISTER( dyablo::GravitySolverFactory, dyablo::GravitySolver_cg, "GravitySolver_cg" );
