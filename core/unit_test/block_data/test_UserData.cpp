#include "gtest/gtest.h"

#include "user_data/UserData.h"
#include "user_data/FieldAccessor.h"
#include "user_data/ParticleAccessor.h"

using namespace dyablo;

namespace dyablo{

void test_fields()
{
  std::string configmap_str = "";
  ConfigMap configMap(configmap_str);

  // Fill default values
  constexpr int ndim = 3;
  configMap.getValue<int>("run", "ndim", ndim);
  uint32_t bx = configMap.getValue<uint32_t>("amr", "bx", 8);
  uint32_t by = configMap.getValue<uint32_t>("amr", "by", 4);
  uint32_t bz = configMap.getValue<uint32_t>("amr", "bz", (ndim==2)?1:4);
  uint32_t level_min = configMap.getValue<uint32_t>("amr", "level_min", 3);
  uint32_t level_max = configMap.getValue<uint32_t>("amr", "level_max", 5);
  configMap.getValue<real_t>("mesh", "xmin", -2);
  configMap.getValue<real_t>("mesh", "ymin", 0);
  configMap.getValue<real_t>("mesh", "zmin", 1);
  configMap.getValue<real_t>("mesh", "xmax", 2);
  configMap.getValue<real_t>("mesh", "ymax", 2);
  configMap.getValue<real_t>("mesh", "zmax", 4);

  AMRmesh pmesh( ndim, std::array<bool,3>{false,false,false}, level_min, level_max);
  ForeachCell foreach_cell( pmesh, configMap );

  UserData U(configMap, foreach_cell);

  U.new_fields({"px","py","pz"});

  EXPECT_TRUE( U.has_field("px") );
  EXPECT_TRUE( U.has_field("py") );
  EXPECT_TRUE( U.has_field("pz") );
  EXPECT_FALSE( U.has_field("xx") );

  //EXPECT_EQ( U.getShape().nbOcts, pmesh.getNumOctants() );
  EXPECT_EQ( U.getShape().bx, bx );
  EXPECT_EQ( U.getShape().by, by );
  EXPECT_EQ( U.getShape().bz, bz );

  // Init px, py, pz
  {
    enum VarIndex {PX, PY, PZ};

    auto Uinit = U.getAccessor( { {"px",PX}, {"py",PY}, {"pz",PZ} } );

    auto cells = foreach_cell.getCellMetaData();

    foreach_cell.foreach_cell( "Init p", U.getShape(),
      KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell )
    {
      auto c = cells.getCellCenter(iCell);
      Uinit.at( iCell, PX ) = c[IX];
      Uinit.at( iCell, PY ) = c[IY];
      Uinit.at( iCell, PZ ) = c[IZ];
    });
  }

  U.new_fields({"p2x","p2y","p2z"});

  // Initialize p2x, p2y, p2z from px, py, pz using different VarIndex in different accessors
  {
    // VarIndex in different order
    enum VarIndex_1 {PZ_1, PY_1, PX_1};
    enum VarIndex_2 {PY_2, PZ_2, PX_2};

    auto U1 = U.getAccessor( { {"px",PX_1}, {"py",PY_1}, {"pz",PZ_1} } );
    auto U2 = U.getAccessor( { {"p2x",PX_2}, {"p2y",PY_2}, {"p2z",PZ_2} } );

    foreach_cell.foreach_cell( "Copy p2", U.getShape(),
      KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell )
    {
      U2.at( iCell, PX_2 ) = U1.at( iCell, PX_1 ) + 1.0;
      U2.at( iCell, PY_2 ) = U1.at( iCell, PY_1 ) + 1.0;
      U2.at( iCell, PZ_2 ) = U1.at( iCell, PZ_1 ) + 1.0;
    });
  }

  // Verify that p2xyz has the right position
  {
    enum VarIndex {PX, PZ, PY};

    auto U2 = U.getAccessor( { {"p2x",PX}, {"p2y",PY}, {"p2z",PZ} } );

    auto cells = foreach_cell.getCellMetaData();

    int error_count = 0;
    foreach_cell.reduce_cell( "Check p2", U.getShape(),
      KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell, int& error_count )
    {
      auto c = cells.getCellCenter(iCell);
      if( U2.at( iCell, PX ) != c[IX] + 1.0 )
        error_count++;
      if( U2.at( iCell, PY ) != c[IY] + 1.0 )
        error_count++;
      if( U2.at( iCell, PZ ) != c[IZ] + 1.0 )
        error_count++;
    }, error_count);

    EXPECT_EQ( 0, error_count );
  }

  U.move_field("px", "p2x");
  U.move_field("py", "p2y");
  U.move_field("pz", "p2z");

  EXPECT_TRUE( U.has_field("px") );
  EXPECT_TRUE( U.has_field("py") );
  EXPECT_TRUE( U.has_field("pz") );
  EXPECT_FALSE( U.has_field("p2x") );
  EXPECT_FALSE( U.has_field("p2y") );
  EXPECT_FALSE( U.has_field("p2z") );

  // Verify that pxyz has been overwritten
  {
    auto px = U.getFieldCopy("px");
    auto py = U.getFieldCopy("py");
    auto pz = U.getFieldCopy("pz");

    auto cells = foreach_cell.getCellMetaData();

    int error_count = 0;
    foreach_cell.reduce_cell( "Check p overwrite", px.getShape(),
      KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell, int& error_count )
    {
      auto c = cells.getCellCenter(iCell);
      if( px.at_ivar( iCell, 0) != c[IX] + 1.0 )
        error_count++;
      if( py.at_ivar( iCell, 0) != c[IY] + 1.0 )
        error_count++;
      if( pz.at_ivar( iCell, 0) != c[IZ] + 1.0 )
        error_count++;
    }, error_count);

    EXPECT_EQ( 0, error_count );
  }
}

/// Count cells where Ua does not contain cell position in (PX,PY,PZ) and in ivars (0,1,2)
template< typename Accessor_t, typename IterSpace_t >
int count_position_errors( ForeachCell& foreach_cell, const IterSpace_t& iter_space, const Accessor_t& Ua, VarIndex PX, VarIndex PY, VarIndex PZ )
{
  auto cells = foreach_cell.getCellMetaData();
  int error_count = 0;
  foreach_cell.reduce_cell( "count_position_errors", iter_space,
    KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell, int& error_count )
  {
    auto c = cells.getCellCenter(iCell);
    if( Ua.at( iCell, PX ) != c[IX] ) error_count++;
    if( Ua.at( iCell, PY ) != c[IY] ) error_count++;
    if( Ua.at( iCell, PZ ) != c[IZ] ) error_count++;
  }, error_count);
  return error_count;
}

/// Conversions between accessors with different MAX_FIELD_COUNT (static or DYNAMIC_FIELD_COUNT)
void test_accessor_conversions()
{
  std::string configmap_str = "";
  ConfigMap configMap(configmap_str);

  constexpr int ndim = 3;
  configMap.getValue<int>("run", "ndim", ndim);
  configMap.getValue<uint32_t>("amr", "bx", 8);
  configMap.getValue<uint32_t>("amr", "by", 4);
  configMap.getValue<uint32_t>("amr", "bz", 4);
  uint32_t level_min = configMap.getValue<uint32_t>("amr", "level_min", 3);
  uint32_t level_max = configMap.getValue<uint32_t>("amr", "level_max", 5);

  AMRmesh pmesh( ndim, std::array<bool,3>{false,false,false}, level_min, level_max);
  ForeachCell foreach_cell( pmesh, configMap );
  auto cells = foreach_cell.getCellMetaData();

  UserData U(configMap, foreach_cell);
  U.new_fields({"px","py","pz"});
  U.new_intermediate_fields({"px","py","pz"});

  enum VarIndex_pos {PX, PY, PZ};
  UserData::FieldAccessor_fulltree U_static = U.getAccessor_fulltree( { {"px",PX}, {"py",PY}, {"pz",PZ} } );

  constexpr bool with_locals = true, without_ghosts = false, with_intermediates = true;
  ForeachCell::IterationSpace_fullArray_impl<with_locals, without_ghosts, with_intermediates, without_ghosts> iter_space_fulltree( U_static.getShape() );
  foreach_cell.foreach_cell( "Init p", iter_space_fulltree,
    KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell )
  {
    auto c = cells.getCellCenter(iCell);
    U_static.at( iCell, PX ) = c[IX];
    U_static.at( iCell, PY ) = c[IY];
    U_static.at( iCell, PZ ) = c[IZ];
  });
  ASSERT_EQ( 0, count_position_errors( foreach_cell, iter_space_fulltree, U_static, PX, PY, PZ ) );

  // Static -> dynamic, with intermediates
  {
    UserData::FieldAccessor_fulltree_impl<DYNAMIC_FIELD_COUNT> U_dynamic = U_static;
    EXPECT_EQ( 3, U_dynamic.nbFields() );
    EXPECT_EQ( 0, count_position_errors( foreach_cell, iter_space_fulltree, U_dynamic, PX, PY, PZ ) );
  }

  // Static -> dynamic, leaves only
  {
    UserData::FieldAccessor U_static_leaves = U.getAccessor( { {"px",PX}, {"py",PY}, {"pz",PZ} } );
    UserData::FieldAccessor_impl<DYNAMIC_FIELD_COUNT> U_dynamic = U_static_leaves;
    EXPECT_EQ( 3, U_dynamic.nbFields() );
    EXPECT_EQ( 0, count_position_errors( foreach_cell, U.getShape(), U_dynamic, PX, PY, PZ ) );
  }

  // Dynamic accessor from UserData, VarIndex in a different order than fields_info
  {
    enum Varindex_d {PZ_d, PY_d, PX_d};
    auto U_dynamic = U.getAccessor<DYNAMIC_FIELD_COUNT>( { {"px",PX_d}, {"py",PY_d}, {"pz",PZ_d} } );
    EXPECT_EQ( 3, U_dynamic.nbFields() );
    EXPECT_EQ( 0, count_position_errors( foreach_cell, U.getShape(), U_dynamic, PX_d, PY_d, PZ_d ) );

    // Dynamic -> static
    UserData::FieldAccessor_impl<3> U_static3( U_dynamic );
    EXPECT_EQ( 3, U_static3.nbFields() );
    EXPECT_EQ( 0, count_position_errors( foreach_cell, U.getShape(), U_static3, PX_d, PY_d, PZ_d ) );
    // 3 fields don't fit in MAX_FIELD_COUNT = 2
    EXPECT_THROW( (void)UserData::FieldAccessor_impl<2>{ U_dynamic }, std::runtime_error );
  }

  // Static -> dynamic -> static, with intermediates
  {
    UserData::FieldAccessor_fulltree_impl<DYNAMIC_FIELD_COUNT> U_dynamic = U_static;
    UserData::FieldAccessor_fulltree_impl<8> U_static8( U_dynamic );
    EXPECT_EQ( 3, U_static8.nbFields() );
    EXPECT_EQ( 0, count_position_errors( foreach_cell, iter_space_fulltree, U_static8, PX, PY, PZ ) );
  }

  // Static -> larger static, with intermediates and leaves only
  {
    UserData::FieldAccessor_fulltree_impl<3> U_static3 = U.getAccessor_fulltree<3>( { {"px",PX}, {"py",PY}, {"pz",PZ} } );
    UserData::FieldAccessor_fulltree U_default = U_static3;
    EXPECT_EQ( 3, U_default.nbFields() );
    EXPECT_EQ( 0, count_position_errors( foreach_cell, iter_space_fulltree, U_default, PX, PY, PZ ) );

    UserData::FieldAccessor U_default_leaves = U.getAccessor<3>( { {"px",PX}, {"py",PY}, {"pz",PZ} } );
    EXPECT_EQ( 3, U_default_leaves.nbFields() );
    EXPECT_EQ( 0, count_position_errors( foreach_cell, U.getShape(), U_default_leaves, PX, PY, PZ ) );

    static_assert( !std::is_convertible_v<UserData::FieldAccessor, UserData::FieldAccessor_impl<3>>, "Static accessor must not convert to a smaller MAX_FIELD_COUNT" );
  }

  // Accessor used to communicate an array : default static accessor when MAX_FIELD_COUNT fits, dynamic otherwise
  static_assert( std::is_same_v<FieldAccessor_default_or_dynamic_t<UserData::FieldAccessor_impl<3>>, UserData::FieldAccessor> );
  static_assert( std::is_same_v<FieldAccessor_default_or_dynamic_t<const UserData::FieldAccessor_fulltree_impl<DEFAULT_MAX_FIELD_COUNT>>, UserData::FieldAccessor_fulltree> );
  static_assert( std::is_same_v<FieldAccessor_default_or_dynamic_t<UserData::FieldAccessor_impl<DEFAULT_MAX_FIELD_COUNT+1>>, UserData::FieldAccessor_impl<DYNAMIC_FIELD_COUNT>> );
  static_assert( std::is_same_v<FieldAccessor_default_or_dynamic_t<UserData::FieldAccessor_fulltree_impl<DYNAMIC_FIELD_COUNT>>, UserData::FieldAccessor_fulltree_impl<DYNAMIC_FIELD_COUNT>> );
  static_assert( std::is_same_v<FieldAccessor_default_or_dynamic_t<ForeachCell::CellArray_global_ghosted>, UserData::FieldAccessor_impl<DYNAMIC_FIELD_COUNT>> );

  // CellArray -> accessor : VarIndex i are field i of the array
  {
    // This tests CellArray itself : construct it directly instead of using temporary fields
    ForeachCell::CellArray_global_ghosted::Shape_t A_shape = U.getShape();
    A_shape.nbFields = 3;
    A_shape.nbIntermediateOcts = 0;
    A_shape.nbIntermediateGhosts = 0;
    ForeachCell::CellArray_global_ghosted A( "A", A_shape );
    foreach_cell.foreach_cell( "Init A", A.getShape(),
      KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell )
    {
      auto c = cells.getCellCenter(iCell);
      A.at( iCell, 0 ) = c[IX];
      A.at( iCell, 1 ) = c[IY];
      A.at( iCell, 2 ) = c[IZ];
    });
    UserData::FieldAccessor_impl<DYNAMIC_FIELD_COUNT> U_dynamic( A );
    EXPECT_EQ( 3, U_dynamic.nbFields() );
    EXPECT_EQ( 0, count_position_errors( foreach_cell, A.getShape(), U_dynamic, (VarIndex)0, (VarIndex)1, (VarIndex)2 ) );

    UserData::FieldAccessor_impl<3> U_static3( A );
    EXPECT_EQ( 3, U_static3.nbFields() );
    EXPECT_EQ( 0, count_position_errors( foreach_cell, A.getShape(), U_static3, (VarIndex)0, (VarIndex)1, (VarIndex)2 ) );
    // 3 fields don't fit in MAX_FIELD_COUNT = 2
    EXPECT_THROW( (void)UserData::FieldAccessor_impl<2>{ A }, std::runtime_error );

    static_assert( !std::is_convertible_v<ForeachCell::CellArray_global_ghosted, UserData::FieldAccessor_impl<DYNAMIC_FIELD_COUNT>>, "CellArray -> accessor must be explicit" );
  }
}

void test_particles()
{
  std::string configmap_str = "";
  ConfigMap configMap(configmap_str);

  // Fill default values
  constexpr int ndim = 3;
  configMap.getValue<int>("run", "ndim", ndim);
  /*uint32_t bx = */configMap.getValue<uint32_t>("amr", "bx", 8);
  /*uint32_t by = */configMap.getValue<uint32_t>("amr", "by", 4);
  /*uint32_t bz = */configMap.getValue<uint32_t>("amr", "bz", (ndim==2)?1:4);
  uint32_t level_min = configMap.getValue<uint32_t>("amr", "level_min", 3);
  uint32_t level_max = configMap.getValue<uint32_t>("amr", "level_max", 5);
  real_t xmin = configMap.getValue<real_t>("mesh", "xmin", -2);
  real_t ymin = configMap.getValue<real_t>("mesh", "ymin", 0);
  real_t zmin = configMap.getValue<real_t>("mesh", "zmin", 1);
  real_t xmax = configMap.getValue<real_t>("mesh", "xmax", 2);
  real_t ymax = configMap.getValue<real_t>("mesh", "ymax", 2);
  real_t zmax = configMap.getValue<real_t>("mesh", "zmax", 4);

  AMRmesh pmesh( ndim, std::array<bool,3>{false,false,false}, level_min, level_max);
  ForeachCell foreach_cell( pmesh, configMap );

  UserData U(configMap, foreach_cell);

  uint32_t px=10, py=10, pz=10;
  uint32_t nParticles_tot = px*py*pz;

  U.new_ParticleArray("p1", nParticles_tot);

  EXPECT_TRUE( U.has_ParticleArray("p1") );

  U.new_ParticleAttribute( "p1", "ax" );
  U.new_ParticleAttribute( "p1", "ay" );
  U.new_ParticleAttribute( "p1", "az" );

  EXPECT_TRUE( U.has_ParticleAttribute("p1", "ax") );
  EXPECT_TRUE( U.has_ParticleAttribute("p1", "ay") );
  EXPECT_TRUE( U.has_ParticleAttribute("p1", "az") );

  ForeachParticle foreach_particle( pmesh, configMap );

  enum VarIndex_p1{ IAX, IAY, IAZ };

  {
    auto P_pos = U.getParticleArray("p1");

    foreach_particle.foreach_particle( "set_particle_pos", P_pos,
      PARTICLE_LAMBDA( ParticleData::ParticleIndex iPart )
    {
        uint32_t ix =  iPart%px;
        uint32_t iy = (iPart/px)%py;
        uint32_t iz =  iPart/(px*py);

        P_pos.pos( iPart, IX ) = ((ix+0.5)/px)*(xmax-xmin)+xmin;
        P_pos.pos( iPart, IY ) = ((iy+0.5)/py)*(ymax-ymin)+ymin;
        P_pos.pos( iPart, IZ ) = (ndim-2)*((iz+0.5)/pz);
        P_pos.pos( iPart, IZ ) = P_pos.pos( iPart, IZ )*(zmax-zmin)+zmin;
    });
  }

  U.distributeParticles( "p1" );

  auto P_pos = U.getParticleArray("p1");

  {
    auto P_in = U.getParticleAccessor( "p1", {{"ax", IAX}, {"ay", IAY}, {"az", IAZ}} );
    foreach_particle.foreach_particle( "copy_particle_pos", P_in.getShape(),
      PARTICLE_LAMBDA( ParticleData::ParticleIndex iPart )
    {
        P_in.at(iPart, IAX) = P_pos.pos( iPart, IX );
        P_in.at(iPart, IAY) = P_pos.pos( iPart, IY );
        P_in.at(iPart, IAZ) = P_pos.pos( iPart, IZ );
    });
  }

  U.move_ParticleAttribute( "p1", "bx", "ax" );
  U.move_ParticleAttribute( "p1", "by", "ay" );
  U.move_ParticleAttribute( "p1", "bz", "az" );

  {
    auto P_out = U.getParticleAccessor( "p1", {{"bx", IAX}, {"by", IAY}, {"bz", IAZ}} );
    int errs=0;
    foreach_particle.reduce_particle( "copy_particle_pos", P_out.getShape(),
      PARTICLE_LAMBDA( ParticleData::ParticleIndex iPart, int& errs )
    {
        if( P_out.at(iPart, IAX) != P_pos.pos( iPart, IX ) )
          errs++;
        if( P_out.at(iPart, IAY) != P_pos.pos( iPart, IY ) )
          errs++;
        if( P_out.at(iPart, IAZ) != P_pos.pos( iPart, IZ ) )
          errs++;
    }, errs);

    EXPECT_EQ(errs, 0);
  }

}


} // namespace dyablo

TEST(Test_UserData, fields)
{
  dyablo::test_fields();
}

TEST(Test_UserData, accessor_conversions)
{
  dyablo::test_accessor_conversions();
}

TEST(Test_UserData, particles)
{
  dyablo::test_particles();
}