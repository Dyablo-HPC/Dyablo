#include <fstream>
#include <iostream>
#include <stdexcept>
#include "Friedmann.h"
using namespace std;

// A Structure for the Grafic Header format
struct hdrparam{
  int32_t nx,ny,nz;
  float dx;
  float xo,yo,zo;
  float astart;
  float om,ov,H0;
};

// A Structure for Supercomoving Units
struct supercomoving{
    
  double rstar; 
  double rhostar;
  double tstar; 
  double vstar; 
  double pstar; 
};



// The Grafic IC class
class grafic{
 public:

  hdrparam hdr;   // the header
  float ob; // ugly fix for omegab not being present in the grafic header...
  supercomoving cosmounits;// supercomoving star units
  friedmann cosmotime;

  int32_t levelx,levely,levelz;
  
  // the IC cubes
  float *dens;
  float *velx;
  float *vely;
  float *velz;

  Kokkos::View<float*> kdens;
  Kokkos::View<float*> kvelx;
  Kokkos::View<float*> kvely;
  Kokkos::View<float*> kvelz;

  //======================== methods for 

  // .. reading hdr
  void readhdr();

  // .. allocating and reading the IC data cubes
  void readdata(std::string);

  //... computing supercomoving units
  void compute_supercomoving();

  //... setting up cosmological times 
  void setup_cosmotime();

  void printHeader();

  int getLevel(int);

};


// a simple method to read grafic headers 
void grafic::readhdr(){
  int32_t tag;
  fstream gfile ;
  
  gfile.open("IC/ic_deltab",ios::in|ios::binary);
  gfile.read((char*)&tag,sizeof(tag));
  gfile.read((char*)&hdr,sizeof(hdrparam));
  gfile.close();
}

// a simple method to compute supercomoving star units
void grafic::compute_supercomoving(){

  // Some conversion factors to implement the supercomoving variables
  double cosmo_H0 = hdr.H0 * 1e3 / (1e6*PARSEC); // Hubble constant (s-1)
  double cosmo_rhoc = 3.* cosmo_H0 * cosmo_H0 / (8.*M_PI * NEWTON_G); // comoving critical density (kg/m3)
  double cosmo_om=hdr.om;
  //float cosmo_aexp=hdr.astart;

  // supercomoving units
  cosmounits.rstar = hdr.nx * hdr.dx * (1e6 * PARSEC); // box size in m                               
  cosmounits.rhostar = cosmo_rhoc * cosmo_om;
  cosmounits.tstar = 2. / cosmo_H0 / sqrt(cosmo_om); // sec
  cosmounits.vstar = cosmounits.rstar / cosmounits.tstar; //m/s
  cosmounits.pstar = cosmounits.rhostar * cosmounits.vstar * cosmounits.vstar;

}


// a simple method to read (dens +velx/y/z) rafic headers + data cubes
void grafic::readdata(std::string inputDir){
  int32_t tag;
  fstream gfile;
  int i;
  float *offset=0;
  
  // Reading the density
  gfile.open(inputDir + "/ic_deltab", ios::in|ios::binary);
  if (gfile.is_open()) {
      gfile.read((char*)&tag,sizeof(tag));
      gfile.read((char*)&hdr,sizeof(hdrparam));
      gfile.read((char*)&tag,sizeof(tag)); 

    int size = hdr.nx*hdr.ny*hdr.nz;
    dens=(float*)calloc(size,sizeof(float));

    offset=dens;
    for(i=0;i<hdr.nz;i++){
      gfile.read((char*)&tag,sizeof(tag));
      gfile.read((char*)(offset),sizeof(float)*hdr.nx*hdr.ny);
      gfile.read((char*)&tag,sizeof(tag));
      offset+=hdr.nx*hdr.ny;
    }

    gfile.close();  
   
    kdens =  Kokkos::View<float*>("kdens", size);
    auto mirror = create_mirror_view(kdens);
    // populate h_a
    for(i=0; i<size; i++)
      mirror(i) = dens[i];
    // Copy (dest, source)
    deep_copy(kdens, mirror);
  }
  else{
        std::cout << "Error opening file" << std::endl;
        throw std::invalid_argument( "Error while opening directory " + inputDir);
  }  
  
  // Reading the 3 velocities
  gfile.open(inputDir + "/ic_velbx", ios::in|ios::binary);
  if (gfile.is_open()) {
    gfile.read((char*)&tag,sizeof(tag));
    gfile.read((char*)&hdr,sizeof(hdrparam));
    gfile.read((char*)&tag,sizeof(tag));   
    
    int size = hdr.nx*hdr.ny*hdr.nz;
    velx=(float*)calloc(hdr.nx*hdr.ny*hdr.nz,sizeof(float));

    offset=velx;
    for(i=0;i<hdr.nz;i++){
      gfile.read((char*)&tag,sizeof(tag));
      gfile.read((char*)(offset),sizeof(float)*hdr.nx*hdr.ny);
      gfile.read((char*)&tag,sizeof(tag));
      offset+=hdr.nx*hdr.ny;
    }    
    gfile.close(); 

    kvelx =  Kokkos::View<float*>("kvelx", size);
    auto mirror = create_mirror_view(kvelx);
    // populate h_a
    for(i=0; i<size; i++)
      mirror(i) = velx[i];
    // Copy (dest, source)
    deep_copy(kvelx, mirror);
  }
  else{
        std::cout << "Error opening file" << std::endl;
        throw std::invalid_argument( "Error while opening directory " + inputDir);
  }     
  
  gfile.open(inputDir + "/ic_velby", ios::in|ios::binary);
  if (gfile.is_open()) {
    gfile.read((char*)&tag,sizeof(tag));
    gfile.read((char*)&hdr,sizeof(hdrparam));
    gfile.read((char*)&tag,sizeof(tag));   
    
    int size = hdr.nx*hdr.ny*hdr.nz;
    vely=(float*)calloc(hdr.nx*hdr.ny*hdr.nz,sizeof(float));

    offset=vely;
    for(i=0;i<hdr.nz;i++){
      gfile.read((char*)&tag,sizeof(tag));
      gfile.read((char*)(offset),sizeof(float)*hdr.nx*hdr.ny);
      gfile.read((char*)&tag,sizeof(tag));
      offset+=hdr.nx*hdr.ny;
    } 
    gfile.close();  

    kvely =  Kokkos::View<float*>("kvely", size);
    auto mirror = create_mirror_view(kvely);
    // populate h_a
    for(i=0; i<size; i++)
      mirror(i) = vely[i];
    // Copy (dest, source)
    deep_copy(kvely, mirror);
  }
  else{
        std::cout << "Error opening file" << std::endl;
        throw std::invalid_argument( "Error while opening directory " + inputDir);
  }    
  
  gfile.open(inputDir + "/ic_velbz", ios::in|ios::binary);
  if (gfile.is_open()) {
    gfile.read((char*)&tag,sizeof(tag));
    gfile.read((char*)&hdr,sizeof(hdrparam));
    gfile.read((char*)&tag,sizeof(tag));   
    
    int size = hdr.nx*hdr.ny*hdr.nz;
    velz=(float*)calloc(hdr.nx*hdr.ny*hdr.nz,sizeof(float));

    offset=velz;
    for(i=0;i<hdr.nz;i++){
      gfile.read((char*)&tag,sizeof(tag));
      gfile.read((char*)(offset),sizeof(float)*hdr.nx*hdr.ny);
      gfile.read((char*)&tag,sizeof(tag));
      offset+=hdr.nx*hdr.ny;
    }   
    gfile.close();  

    kvelz =  Kokkos::View<float*>("kvelz", size);
    auto mirror = create_mirror_view(kvelz);
    // populate h_a
    for(i=0; i<size; i++)
      mirror(i) = velz[i];
    // Copy (dest, source)
    deep_copy(kvelz, mirror);

  }
  else{
        std::cout << "Error opening file" << std::endl;
        throw std::invalid_argument( "Error while opening directory " + inputDir);
  }

  levelx = getLevel(hdr.nx);  
  levely = getLevel(hdr.ny);  
  levelz = getLevel(hdr.nz);  
}

//===========================================================
void grafic::setup_cosmotime(){
  cosmotime.setup_friedmann(hdr.astart*0.95,1.05,hdr.om,hdr.ov,262144);
  cosmotime.compute_friedmann();

}

/**
 * Print header
*/
void grafic::printHeader(){

 std::cout << "GRAFIC : header " << std::endl 
           << "nx = " << hdr.nx << std::endl
           << "ny = " << hdr.ny << std::endl
           << "nz = " << hdr.nz << std::endl
           << "levelx = " << levelx << std::endl
           << "levely = " << levely << std::endl
           << "levelz = " << levelz << std::endl
           << "x0 = " << hdr.xo << std::endl
           << "y0 = " << hdr.yo << std::endl
           << "z0 = " << hdr.zo << std::endl
           << "dx = " << hdr.dx << std::endl
           << "astart = " << hdr.astart << std::endl
           << "H0 = " << hdr.H0 << std::endl
           << "om = " << hdr.om << std::endl
           << "ov = " << hdr.ov << std::endl
           << "##########################" << std::endl;

}


/**
 * Get the power of a given number
*/
int grafic::getLevel(int n){
    
    int level = 0;

    if(n>0)
    {
        while(n%2 == 0)
        {
            n/=2;
            level++;
        }

}
    return level;

}
