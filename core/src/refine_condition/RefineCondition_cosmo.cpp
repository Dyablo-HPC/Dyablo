#include "refine_condition/RefineCondition_base.h"

#include "kokkos_shared.h"
#include "foreach_cell/ForeachCell.h"
#include "utils_hydro.h"

namespace dyablo {


class RefineCondition_cosmo : public RefineCondition
{
public:
  RefineCondition_cosmo( ConfigMap& configMap,
                ForeachCell& foreach_cell,
                Timers& timers )
    : foreach_cell(foreach_cell),
      //timers(timers),
      mass_factor_min ( configMap.getValue<real_t>("amr", "epsilon_coarsen", 1) ),
      mass_factor_max ( configMap.getValue<real_t>("amr", "epsilon_refine", 8) ),
      mass0 ( configMap.getValue<real_t>("cosmology", "mass0", 0.001) )

  {}

  void mark_cells( const UserData& U )
  {
    int ndim = foreach_cell.getDim();
    if( ndim == 2 )
      mark_cells_aux<2>( U );
    else if( ndim == 3 )
      mark_cells_aux<3>( U );
  }

  template< int ndim >
  void mark_cells_aux( const UserData& U  )
  {
    using CellIndex = ForeachCell::CellIndex;

    real_t mass_factor_min = this->mass_factor_min;
    real_t mass_factor_max = this->mass_factor_max;
    real_t mass0 = this->mass0;

    enum VarIndex_rho{ID, IDP};

    auto Uin = U.getAccessor( {{"rho", ID}, {"rho_bak", IDP}} );

    ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();

    uint32_t nbOcts = foreach_cell.get_amr_mesh().getNumOctants();
    Kokkos::View<real_t*> masses("Oct_mass", nbOcts);
    foreach_cell.foreach_cell( "RefineCondition_generic::mark_cells", Uin.getShape(),
      KOKKOS_LAMBDA( const CellIndex& iCell )
    {
        auto cell_size = cells.getCellSize(iCell);
        real_t mass = (Uin.at(iCell, ID) + Uin.at(iCell, IDP))*cell_size[IX]*cell_size[IY]*cell_size[IZ];
           
           //if(mass>8*mass0)
         // std::cout << Uin.at(iCell, ID) << " " << Uin.at(iCell, IDP) << " " << cell_size[IX] << " " << mass << " " << mass_factor_max << std::endl;
         
      Kokkos::atomic_fetch_max( &masses( iCell.getOct() ), mass );
    });

    AMRmesh& pmesh = foreach_cell.get_amr_mesh();
    int level_min = pmesh.get_level_min();
    int level_max = pmesh.get_level_max();
    const LightOctree& lmesh = pmesh.getLightOctree();    
    Kokkos::View<uint32_t*> markers_iOct("markers_iOct", nbOcts);
    Kokkos::View<int*> markers_marker("markers_marker", nbOcts);
    uint32_t nb_markers = 0;
    Kokkos::parallel_scan( "MarkOctantsHydroFunctor::compress_markers", nbOcts,
      KOKKOS_LAMBDA( uint32_t iOct, uint32_t& nb_markers, bool final )
    {
      uint8_t level = lmesh.getLevel({iOct,false});
      real_t mass = masses(iOct);

      // -1 means coarsen
      //  0 means don't modify
      // +1 means refine      
      int criterion = 0;
      if (mass < mass_factor_min*mass0)
        criterion = -1;
      if (mass > mass_factor_max*mass0)
        criterion = 1;

          //    std::cout << mass << " " << mass0 << " " << mass_factor_min 
           //   << " " << mass_factor_max << " " << criterion << std::endl;

      // Don't coarsen/refine out of [level_min, level_max]
      if( level >= level_max && criterion==1 )
        criterion = 0;
      if( level <= level_min && criterion==-1 )
        criterion = 0;

      if( criterion != 0 )
      {
        if( final )
        {
          markers_iOct(nb_markers) = iOct;
          markers_marker(nb_markers) = criterion;
        }
        nb_markers ++;
      }
    }, nb_markers);


    //double max=0;
    //Kokkos::parallel_reduce( "toto", nbOcts, KOKKOS_LAMBDA( uint32_t i, double& max )
    //{
    //  real_t mass = masses(i);
    //  if(mass>max)
     //   max=mass;
    //}, Kokkos::Max<double>(max));

    //printf(" max=%f\n", max);


    auto markers_iOct_host = Kokkos::create_mirror_view(markers_iOct);
    auto markers_marker_host = Kokkos::create_mirror_view(markers_marker);
    Kokkos::deep_copy( markers_iOct_host, markers_iOct );
    Kokkos::deep_copy( markers_marker_host, markers_marker );

    Kokkos::parallel_for( "MarkOctantsHydroFunctor::set_markers_pablo", 
                        Kokkos::RangePolicy<Kokkos::OpenMP>(0,nb_markers),
                        [&](uint32_t i)
    {
      uint32_t iOct = markers_iOct_host(i);
      int marker = markers_marker_host(i);

      pmesh.setMarker(iOct, marker);
    });
  }

private:
  ForeachCell& foreach_cell;
  //Timers& timers;
  real_t mass_factor_min, mass_factor_max, mass0;  
};


} // namespace dyablo 

FACTORY_REGISTER( dyablo::RefineConditionFactory, dyablo::RefineCondition_cosmo, "RefineCondition_cosmo" );