/**
 * \author A. Durocher
 * Tests Conjuguate Gradient gravity solver
 */

//https://github.com/boostorg/test/issues/220
#if defined(__NVCC__)
#define BOOST_PP_VARIADICS 1
#endif
#include <boost/test/unit_test.hpp>

#include "muscl_block/utils_block.h"
#include "shared/amr/AMRmesh.h"
#include "muscl_block/gravity/GravitySolver_cg.h"
#include "muscl_block/io/IOManager_hdf5.h"

namespace dyablo {
namespace constants{
  constexpr double Pi = 3.14;
}
namespace muscl_block {

//https://arxiv.org/pdf/1712.07070.pdf , Appendix A
struct Hernquist{
  constexpr static real_t G = 1/(4*dyablo::constants::Pi);
  constexpr static real_t rho0 = 1;
  constexpr static real_t r0 = 0.01;
  constexpr static real_t L = 1;
  
  constexpr static real_t M = 2*dyablo::constants::Pi*r0*r0*r0*rho0;

  static real_t rho(real_t r2)
  {
    real_t r = std::sqrt(r2)*L;
    return rho0/( r/r0 * std::pow(1 + r/r0, 3) );
  }

  static real_t phi(real_t r2)
  {
    real_t r = std::sqrt(r2)*L;
    return -G*M / (r+r0);
  }

  // density trigger for refinement
  static real_t rhomax(int level)
  {
    int GAMER_level = level+2-6; // for 4³ blocks - level_min = 6
    return 1E-2 * std::pow( 4, GAMER_level );
  }
};

std::shared_ptr<AMRmesh> mesh_uniformgrid_noperiodic_sphere()
{
  std::cout << "// =========================================\n";
  std::cout << "// Testing GravitySolver_gc...\n";
  std::cout << "// Grid : uniform \n";
  std::cout << "// Boundary conditions : absorbing \n";
  std::cout << "// =========================================\n";

  std::cout << "Create mesh..." << std::endl;
  std::shared_ptr<AMRmesh> amr_mesh; //solver->amr_mesh 
  {
    int ndim = 3;
    int level_min = 4;
    int level_max = level_min+3;
    amr_mesh = std::make_shared<AMRmesh>(ndim, ndim, std::array<bool,3>{false,false,false}, level_min, level_max);

    //Make uniform grid at level min
    for(int i=0; i<level_min; i++)
    {
      amr_mesh->adaptGlobalRefine();
    }

    uint8_t levels = 4;
    amr_mesh->loadBalance(levels);

    amr_mesh->adapt();
  }

  return amr_mesh;
}

std::shared_ptr<AMRmesh> mesh_uniformgrid_periodic_sphere()
{
  std::cout << "// =========================================\n";
  std::cout << "// Testing GravitySolver_gc...\n";
  std::cout << "// Grid : uniform \n";
  std::cout << "// Boundary conditions : periodic \n";
  std::cout << "// =========================================\n";

  std::cout << "Create mesh..." << std::endl;
  std::shared_ptr<AMRmesh> amr_mesh; //solver->amr_mesh 
  {
    int ndim = 3;
    int level_min = 3;
    int level_max = level_min+3;
    amr_mesh = std::make_shared<AMRmesh>(ndim, ndim, std::array<bool,3>{true,true,true}, level_min, level_max);

    //Make uniform grid at level min
    for(int i=0; i<level_min; i++)
    {
      amr_mesh->adaptGlobalRefine();
    }

    uint8_t levels = 4;
    amr_mesh->loadBalance(levels);

    amr_mesh->adapt();
  }

  return amr_mesh;
}

std::shared_ptr<AMRmesh> mesh_amrgrid_noperiodic_sphere()
{
  std::cout << "// =========================================\n";
  std::cout << "// Testing GravitySolver_gc...\n";
  std::cout << "// Grid : amr \n";
  std::cout << "// Boundary conditions : absorbing \n";
  std::cout << "// =========================================\n";

  std::cout << "Create mesh..." << std::endl;
  std::shared_ptr<AMRmesh> amr_mesh; //solver->amr_mesh 
  {
    int ndim = 3;
    int level_min = 4;
    int level_max = level_min+6;
    uint32_t bx=4, by=4, bz=4;

    amr_mesh = std::make_shared<AMRmesh>(ndim, ndim, std::array<bool,3>{false,false,false}, level_min, level_max);

    //Make uniform grid at level min
    for(int i=0; i<level_min; i++)
    {
      amr_mesh->adaptGlobalRefine();
    }

    for(int level=level_min+1; level<level_max; level++)
    {
      for( uint32_t iOct=0; iOct<amr_mesh->getNumOctants(); iOct++ )
      {
        bitpit::darray3 oct_pos = amr_mesh->getCoordinates(iOct);
        real_t oct_size = amr_mesh->getSize(iOct);
        
        for( uint32_t c=0; c<bx*by*bz; c++ )
        {
          uint32_t cz = c/(bx*by);
          uint32_t cy = (c - cz*bx*by)/bx;
          uint32_t cx = c - cz*bx*by - cy*bx;

          real_t x = oct_pos[IX] + (cx+0.5)*oct_size/bx - 0.5;
          real_t y = oct_pos[IY] + (cy+0.5)*oct_size/by - 0.5;
          real_t z = oct_pos[IZ] + (cz+0.5)*oct_size/bz - 0.5;

          real_t r2 = x*x + y*y + z*z;

          if( Hernquist::rho(r2) > Hernquist::rhomax(level) )
          {
            std::cout << Hernquist::rho(r2) << " : " << Hernquist::rhomax(level) << std::endl;

            amr_mesh->setMarker(iOct, 1);
            break;
          }
        }
      }
      amr_mesh->adapt();
    }

    uint8_t levels = 4;
    amr_mesh->loadBalance(levels);

    amr_mesh->adapt();
  }

  return amr_mesh;
}



/// Tests convergence with 
void test_GravitySolver( std::shared_ptr<AMRmesh> amr_mesh )
{ 
  uint32_t nbOcts = amr_mesh->getNumOctants();
  uint32_t nbGhosts = amr_mesh->getNumGhosts();
  
  // Content of .ini file used ton configure configmap and HydroParams
  char configmap_cstr[] = 
    "[run]\n"
    "solver_name=Hydro_Muscl_Block_3D \n"
    "[output]\n"
    "outputPrefix=sphere_uniformgrid_noperiodic\n"
    "write_variables=rho,igphi,igx,igy,igz\n"
    "[amr]\n"
    "use_block_data=yes\n"
    "bx=4\n"
    "by=4\n"
    "bz=4\n"
    "[gravity]\n"
    "gravity_type=3\n"
    "G=1\n"
    "\n";
  int configmap_cstr_len = sizeof(configmap_cstr);
  char* configmap_charptr = configmap_cstr;
  ConfigMap configMap(configmap_charptr, configmap_cstr_len);
  HydroParams params;
  params.setup(configMap);

  FieldManager fieldMgr = FieldManager::setup(params, configMap);

  id2index_t fm = fieldMgr.get_id2index();
  int nbfields = fieldMgr.nbfields();

  uint32_t bx = 4;
  uint32_t by = 4;
  uint32_t bz = 4;
  uint32_t nbCellsPerOct = bx*by*bz;

  std::cout << "Initialize User Data..." << std::endl;
  DataArrayBlock U("U", nbCellsPerOct, nbfields, nbOcts );
  DataArrayBlock Ughost("Ughost", nbCellsPerOct, nbfields, nbGhosts );
  {
    // Initialize U
    DataArrayBlock::HostMirror U_host = Kokkos::create_mirror_view(U);
    for( uint32_t iOct=0; iOct<nbOcts; iOct++ )
    {
      bitpit::darray3 oct_pos = amr_mesh->getCoordinates(iOct);
      real_t oct_size = amr_mesh->getSize(iOct);
      
      for( uint32_t c=0; c<nbCellsPerOct; c++ )
      {
        uint32_t cz = c/(bx*by);
        uint32_t cy = (c - cz*bx*by)/bx;
        uint32_t cx = c - cz*bx*by - cy*bx;

        real_t x = oct_pos[IX] + (cx+0.5)*oct_size/bx - 0.5;
        real_t y = oct_pos[IY] + (cy+0.5)*oct_size/by - 0.5;
        real_t z = oct_pos[IZ] + (cz+0.5)*oct_size/bz - 0.5;

        real_t r2 = x*x + y*y + z*z;

        U_host(c, ID, iOct) = Hernquist::rho(r2);
      }
    }
    Kokkos::deep_copy( U, U_host );
  }

  Timers timers;

  GravitySolver_cg gravitysolver( 
    configMap,
    params, 
    amr_mesh,
    fm,
    bx, by, bz,
    timers
  );
  IOManager_hdf5 iomanager(
    configMap,
    params, 
    *amr_mesh,
    fm,
    bx, by, bz,
    timers);

  DataArrayBlock Uout("Uout", nbCellsPerOct, nbfields, nbOcts );
  Kokkos::deep_copy(Uout, U);

  gravitysolver.update_gravity_field( U, Ughost, Uout );

  int iter = 0;
  int time = 0;
  iomanager.save_snapshot(Uout, Ughost, iter++, time++);

  

  {
    DataArrayBlock::HostMirror U_host = Kokkos::create_mirror_view(Uout);
    Kokkos::deep_copy(U_host, Uout);
    real_t Phi_ana_max = -100000;
    real_t Phi_num_max = -100000;
    for( uint32_t iOct=0; iOct<nbOcts; iOct++ )
    {
      bitpit::darray3 oct_pos = amr_mesh->getCoordinates(iOct);
      real_t oct_size = amr_mesh->getSize(iOct);
      
      for( uint32_t c=0; c<nbCellsPerOct; c++ )
      {
        uint32_t cz = c/(bx*by);
        uint32_t cy = (c - cz*bx*by)/bx;
        uint32_t cx = c - cz*bx*by - cy*bx;

        real_t x = oct_pos[IX] + (cx+0.5)*oct_size/bx - 0.5;
        real_t y = oct_pos[IY] + (cy+0.5)*oct_size/by - 0.5;
        real_t z = oct_pos[IZ] + (cz+0.5)*oct_size/bz - 0.5;

        real_t r2 = x*x + y*y + z*z;

        Phi_ana_max = max( Phi_ana_max, Hernquist::phi(r2));
        Phi_num_max = max( Phi_num_max, U_host(c, fm[IGPHI], iOct));
      }
    }

    for( uint32_t iOct=0; iOct<nbOcts; iOct++ )
    {
      bitpit::darray3 oct_pos = amr_mesh->getCoordinates(iOct);
      real_t oct_size = amr_mesh->getSize(iOct);
      
      for( uint32_t c=0; c<nbCellsPerOct; c++ )
      {
        uint32_t cz = c/(bx*by);
        uint32_t cy = (c - cz*bx*by)/bx;
        uint32_t cx = c - cz*bx*by - cy*bx;

        real_t x = oct_pos[IX] + (cx+0.5)*oct_size/bx - 0.5;
        real_t y = oct_pos[IY] + (cy+0.5)*oct_size/by - 0.5;
        real_t z = oct_pos[IZ] + (cz+0.5)*oct_size/bz - 0.5;

        real_t r2 = x*x + y*y + z*z;

        real_t Phi_ana = Hernquist::phi(r2)-Phi_ana_max;
        real_t Phi_num = U_host(c, fm[IGPHI], iOct)-Phi_num_max;

        U_host(c, fm[IGPHI], iOct) = U_host(c, fm[IGPHI], iOct);
        U_host(c, fm[IGX], iOct) = Phi_ana;
        U_host(c, fm[IGY], iOct) = Phi_num;
        U_host(c, fm[IGZ], iOct) = std::abs(Phi_ana-Phi_num)/std::abs(Phi_ana);
      }
    }
    Kokkos::deep_copy( Uout, U_host );
  }

  iomanager.save_snapshot(Uout, Ughost, iter++, time++);
  
}

} // namespace muscl_block
} // namespace dyablo

BOOST_AUTO_TEST_SUITE(dyablo)
BOOST_AUTO_TEST_SUITE(muscl_block)
BOOST_AUTO_TEST_SUITE(test_GravitySolver_cg)

BOOST_AUTO_TEST_CASE(test_sphere_uniformgrid_noperiodic)
{
  dyablo::muscl_block::test_GravitySolver(dyablo::muscl_block::mesh_uniformgrid_noperiodic_sphere());
}

BOOST_AUTO_TEST_CASE(test_sphere_uniformgrid_periodic, * boost::unit_test::timeout(5))
{
  dyablo::muscl_block::test_GravitySolver(dyablo::muscl_block::mesh_uniformgrid_periodic_sphere());
}

BOOST_AUTO_TEST_CASE(test_sphere_amrgrid_noperiodic)
{
  dyablo::muscl_block::test_GravitySolver(dyablo::muscl_block::mesh_amrgrid_noperiodic_sphere());
}

BOOST_AUTO_TEST_SUITE_END() /* test_GravitySolver_cg */
BOOST_AUTO_TEST_SUITE_END() /* muscl_block */
BOOST_AUTO_TEST_SUITE_END() /* dyablo */


