module fea

   !! This module contains procedures that are common to FEM-analysis

   implicit none
   save
   private
   public :: displ, initial, buildload, buildstiff, enforce, recover

contains

!
!--------------------------------------------------------------------------------------------------
!
   subroutine initial

!!       This subroutine is mainly used to allocate vectors and matrices

      use fedata
      use link1
      use plane42


      integer, dimension(mdim) :: edof

      integer :: e, nen, nmin, nmax, ebw

!        Hint for continuum elements:
!        integer, parameter :: mdim = 8
!        integer, dimension(mdim) :: edof

!        This subroutine computes the number of global equation,
!        half bandwidth, etc and allocates global arrays.

!        Calculate number of equations
      neqn = 2*nn

      if (.not. banded) then
         allocate (kmat(neqn, neqn))


      else
         bw = 0
         do e = 1, ne
            nen  = element(e)%numnode
            nmin = minval(element(e)%ix(1:nen))   ! laveste
            nmax = maxval(element(e)%ix(1:nen))   ! højeste
            ebw  = 2*(nmax - nmin + 1)            ! bandwidth for dette element
            bw   = max(bw, ebw)                   ! behold højeste
         end do

         allocate(kmat(bw, neqn))
      end if


      allocate (p(neqn), d(neqn))
      allocate (strain(ne, 3), stress(ne, 3))
      allocate (vonmises(ne), principal_stresses(ne, 3))

!        Initial stress and strain
      strain = 0
      stress = 0

      vonmises = 0
      principal_stresses = 0
   end subroutine initial
!
!--------------------------------------------------------------------------------------------------
!
   subroutine displ

      !! This subroutine calculates displacements

      use fedata
      use numeth
      use processor

      integer :: e
      real(wp), dimension(:), allocatable :: plotval

      real(wp), dimension(:), allocatable :: pload

      ! Build load-vector
      call buildload


      ! Save a copy of the load vector (p is overwritten by the solver)
      allocate (pload(neqn))
      pload = p



      ! Build stiffness matrix
      call buildstiff

      ! Remove rigid body modes
      call enforce

      call stopwatch('star')

      if (.not. banded) then
         ! Factor stiffness matrix
         call factor(kmat)
         ! Solve for displacement vector
         call solve(kmat, p)
      else
         ! Factor stiffness matrix
         call bfactor(kmat)
         ! Solve for displacement vector
         call bsolve(kmat, p)

      end if
      call stopwatch('stop')

      ! Transfer results
      d(1:neqn) = p(1:neqn)



      ! Global compliance C = {P}^T {D}
      compliance = dot_product(pload, d)

      ! Recover stress
      call recover


      ! Write h, compliance and Von Mises in A and B to file (Exercise 6.3)
      call writeconvergence

      ! Output results
      call output

      ! Plot deformed structure
      call plotmatlabdef('Deformed')

      ! Plot element values
      allocate (plotval(ne))
      do e = 1, ne
         if (element(e)%id == 1) then
            plotval(e) = stress(e,1)
         else if (element(e)%id == 2) then
            plotval(e) = vonmises(e)
         end if
      end do
      call plotmatlabeval('Von Mises stress', plotval)

      ! Principal stresses (only for continuum elements)
      if (element(1)%id == 2) then
         call plotmatlabevec('Principal stresses', principal_stresses(:,1), &
            principal_stresses(:,2), principal_stresses(:,3))
      end if

   end subroutine displ
!
!--------------------------------------------------------------------------------------------------
!
   subroutine buildload

      !! This subroutine builds the global load vector


      use fedata
      use plane42

      integer :: i, dof
      ! Hint for continuum elements:
      integer :: j, e, eface, nen
      integer, dimension(mdim) :: edof
      real(wp), dimension(mdim) :: xe
      real(wp), dimension(mdim) :: re
      real(wp) :: fe, thk

      ! Build load vector
      p(1:neqn) = 0
      do i = 1, np
         select case(int(loads(i, 1)))
          case( 1 )
            ! Build nodal load contribution
            ! loads(i,2) = node number, loads(i,3) = dof (1 = x, 2 = y), loads(i,4) = force value
            dof = 2*(int(loads(i, 2)) - 1) + int(loads(i, 3))
            p(dof) = p(dof) + loads(i, 4)

          case( 2 )
            ! Build uniformly distributed surface (pressure) load contribution
            e     = int(loads(i, 2))      ! element number
            eface = int(loads(i, 3))      ! face number
            fe    = loads(i, 4)           ! pressure value

            ! Find coordinates and degrees of freedom of the element
            nen = element(e)%numnode
            do j = 1, nen
               xe(2*j-1)   = x(element(e)%ix(j), 1)
               xe(2*j)     = x(element(e)%ix(j), 2)
               edof(2*j-1) = 2 * element(e)%ix(j) - 1
               edof(2*j)   = 2 * element(e)%ix(j)
            end do

            ! Element thickness from the material property
            thk = mprop(element(e)%mat)%thk

            ! Element load vector, then add it into the global load vector
            call plane42_re(xe, eface, fe, thk, re)

            p(edof(1:2*nen)) = p(edof(1:2*nen)) + re(1:2*nen)


          case default
            print *, 'ERROR in fea/buildload'
            print *, 'Load type not known'
            stop
         end select
      end do
   end subroutine buildload
!
!--------------------------------------------------------------------------------------------------
!
   subroutine buildstiff

      !! This subroutine builds the global stiffness matrix from
      !! the local element stiffness matrices

      use fedata
      use link1
      use plane42

      integer :: e, i, j
      integer :: nen
! Hint for system matrix in band form:
      integer :: irow, icol
      integer, dimension(mdim) :: edof
      real(wp), dimension(mdim) :: xe
      real(wp), dimension(mdim, mdim) :: ke
! Hint for modal analysis:
!        real(wp), dimension(mdim, mdim) :: me
      real(wp) :: young, area
      real(wp) :: nu, thk
! Hint for modal analysis and continuum elements:
!        real(wp) :: nu, dens, thk



      ! Reset stiffness matrix
      if (.not. banded) then
         kmat = 0
      else
         kmat = 0
      end if

      do e = 1, ne

         ! Find coordinates and degrees of freedom
         nen = element(e)%numnode
         do i = 1, nen
            xe(2*i-1) = x(element(e)%ix(i),1)
            xe(2*i  ) = x(element(e)%ix(i),2)
            edof(2*i-1) = 2 * element(e)%ix(i) - 1
            edof(2*i)   = 2 * element(e)%ix(i)
         end do

         ! Gather material properties and find element stiffness matrix
         select case( element(e)%id )
          case( 1 )
            young = mprop(element(e)%mat)%young
            area  = mprop(element(e)%mat)%area
            call link1_ke(xe, young, area, ke)

          case( 2 )
            young = mprop(element(e)%mat)%young
            nu = mprop(element(e)%mat)%nu
            thk  = mprop(element(e)%mat)%thk

            call plane42_ke(xe, young, nu, thk, ke)

            !print *, 'ERROR in fea/buildstiff:'
            !print *, 'Stiffness matrix for plane42 elements not implemented -- you need to add your own code here'

         end select

         ! Assemble into global matrix
         if (.not. banded) then
            do i = 1, 2*nen
               do j = 1, 2*nen
                  kmat(edof(i), edof(j)) = kmat(edof(i), edof(j)) + ke(i, j)
               end do
            end do



! Hint: Can you eliminate the loops above by using a different Fortran array syntax?

         else
            do i = 1, 2*nen
               do j = 1, 2*nen
                  irow = edof(i)                 ! Den række vi er i
                  icol = edof(j)                 ! Den søjle vi er i
                  if (irow >= icol) then         ! vi tjekker om vi er under diagonalen
                     kmat(irow - icol + 1, icol) = kmat(irow - icol + 1, icol) + ke(i, j)
                  end if
               end do
            end do
         end if








      end do
   end subroutine buildstiff
!
!--------------------------------------------------------------------------------------------------
!
   subroutine enforce

      !! This subroutine enforces the support boundary conditions

      use fedata

      integer :: i, idof, j, r, c
      real(wp) :: penal

      ! Correct for supports
      if (.not. banded) then
         if (.not. penalty) then
            do i = 1, nb
               idof = int(2*(bound(i,1)-1) + bound(i,2))
               p(1:neqn) = p(1:neqn) - kmat(1:neqn, idof) * bound(i, 3)
               p(idof) = bound(i, 3)
               kmat(1:neqn, idof) = 0
               kmat(idof, 1:neqn) = 0
               kmat(idof, idof) = 1
            end do
         else
            penal = penalty_fac*maxval(kmat)
            do i = 1, nb
               idof = int(2*(bound(i,1)-1) + bound(i,2))
               kmat(idof, idof) = kmat(idof, idof) + penal
               p(idof) = penal * bound(i, 3)
            end do
         end if
      else
         if (.not. penalty) then
            do i = 1, nb
               idof = int(2*(bound(i,1)-1) + bound(i,2))

               ! Column idof, on and below the diagonal
               do j = 1, bw
                  r = idof + j - 1                         ! global row
                  if (r > neqn) exit
                  p(r) = p(r) - kmat(j, idof) * bound(i, 3)
                  kmat(j, idof) = 0
               end do

               ! Row idof, left of the diagonal (stored in earlier columns)
               do j = 2, bw
                  c = idof - j + 1                         ! global column
                  if (c < 1) exit
                  p(c) = p(c) - kmat(j, c) * bound(i, 3)
                  kmat(j, c) = 0
               end do

               kmat(1, idof) = 1                           ! diagonal = 1
               p(idof) = bound(i, 3)
            end do



         else
            penal = penalty_fac*maxval(kmat)
            do i = 1, nb
               idof = int(2*(bound(i,1)-1) + bound(i,2))
               kmat(1, idof) = kmat(1, idof) + penal       ! diagonal is row 1
               p(idof) = penal * bound(i, 3)
            end do
         end if
      end if
   end subroutine enforce
!
!--------------------------------------------------------------------------------------------------
!
   subroutine recover

      !! This subroutine recovers the element stress, element strain,
      !! and nodal reaction forces

      use fedata
      use link1
      use plane42

      integer :: e, i, nen
      integer :: edof(mdim)
      real(wp), dimension(mdim) :: xe, de
      real(wp), dimension(mdim, mdim) :: ke
      real(wp) :: young, area
! Hint for continuum elements:
      real(wp):: nu, dens, thk
      real(wp), dimension(3) :: estrain, estress

      real(wp) :: s11, s22, s12, s1, s2, c, s

      ! Reset force vector
      p = 0

      do e = 1, ne

         ! Find coordinates etc...
         nen = element(e)%numnode
         do i = 1,nen
            xe(2*i-1) = x(element(e)%ix(i), 1)
            xe(2*i)   = x(element(e)%ix(i), 2)
            edof(2*i-1) = 2 * element(e)%ix(i) - 1
            edof(2*i)   = 2 * element(e)%ix(i)
            de(2*i-1) = d(edof(2*i-1))
            de(2*i)   = d(edof(2*i))
         end do

         ! Find stress and strain
         select case( element(e)%id )
          case( 1 )
            young = mprop(element(e)%mat)%young
            area  = mprop(element(e)%mat)%area
            call link1_ke(xe, young, area, ke)
            p(edof(1:2*nen)) = p(edof(1:2*nen)) + matmul(ke(1:2*nen,1:2*nen), de(1:2*nen))
            call link1_ss(xe, de, young, estress, estrain)
            stress(e, 1:3) = estress
            strain(e, 1:3) = estrain
          case( 2 )
            young = mprop(element(e)%mat)%young
            nu = mprop(element(e)%mat)%nu
            call plane42_ss(xe, de, young, nu, estress, estrain)
            stress(e, 1:3) = estress
            strain(e, 1:3) = estrain


            s11 = estress(1)
            s22 = estress(2)
            s12 = estress(3)

            ! Von Mises stress (Eq. 5.24)
            vonmises(e) = sqrt(s11**2 + s22**2 - s11*s22 + 3*s12**2)

            ! Principal stresses (Eq. 5.25)
            s1 = (s11 + s22)/2 + sqrt(((s11 - s22)/2)**2 + s12**2)
            s2 = (s11 + s22)/2 - sqrt(((s11 - s22)/2)**2 + s12**2)

            ! Principal direction (Eq. 5.26), psi = atan2(s,c)/2
            if (s1 - s2 > 0) then
               c = (s11 - s22)/(s1 - s2)
               s = -2*s12/(s1 - s2)
               principal_stresses(e, 3) = atan2(s, c)/2
            else
               principal_stresses(e, 3) = 0      ! s1 = s2: every direction is principal
            end if
            principal_stresses(e, 1) = s1
            principal_stresses(e, 2) = s2


         end select
      end do
   end subroutine recover


   !
!--------------------------------------------------------------------------------------------------
!
   subroutine writeconvergence

      !! Exercise 6.3: finds the elements whose upper-left corner (node 4) is at
      !! point A = (0, 1) and B = (1, 1), computes the Von Mises stress in that
      !! corner, and appends h, compliance, vm(A), vm(B) to convergence.txt

      use fedata
      use plane42

      integer :: e, i, k, ept(2)
      real(wp) :: xe(mdim), de(mdim), estress(3), vm(2), h
      real(wp), parameter :: pa(2) = [0.0_wp, 1.0_wp], pb(2) = [1.0_wp, 1.0_wp]
      real(wp), parameter :: tol = 1.0e-6_wp

      ! Find the elements with node 4 (upper-left corner) at A and B
      ept = 0
      do e = 1, ne
         if (element(e)%id /= 2) cycle
         if (all(abs(x(element(e)%ix(4), 1:2) - pa) < tol)) ept(1) = e
         if (all(abs(x(element(e)%ix(4), 1:2) - pb) < tol)) ept(2) = e
      end do
      if (any(ept == 0)) then
         ! Not the Exercise 6.3 beam (e.g. competition model): just report the compliance
         print '(a, es14.6)', ' C =', compliance
         do i = 1, np
            if (loads(i, 1) == 1) print '(a, i0, a, i0, a, f14.9)', ' Displacement at load node ', &
               int(loads(i, 2)), ' (dof ', int(loads(i, 3)), ') =', d(2*int(loads(i, 2)) - 2 + int(loads(i, 3)))
         end do
         return
      end if

      ! Von Mises stress in the upper-left corner (xi, eta) = (-1, 1)
      do k = 1, 2
         e = ept(k)
         do i = 1, 4
            xe(2*i-1) = x(element(e)%ix(i), 1)
            xe(2*i)   = x(element(e)%ix(i), 2)
            de(2*i-1) = d(2*element(e)%ix(i) - 1)
            de(2*i)   = d(2*element(e)%ix(i))
         end do
         call plane42_ss_point(xe, de, mprop(element(e)%mat)%young, &
            mprop(element(e)%mat)%nu, -1.0_wp, 1.0_wp, estress)
         vm(k) = sqrt(estress(1)**2 + estress(2)**2 - estress(1)*estress(2) + 3*estress(3)**2)
      end do

      ! Element size (square elements)
      h = xe(3) - xe(1)

      print '(a, f10.6, a, es14.6, a, f12.4, a, f12.4)', ' h =', h, '  C =', compliance, &
         '  vm(A) =', vm(1), '  vm(B) =', vm(2)

      open (20, file = 'convergence.txt', position = 'append')
      write (20, '(4es20.10)') h, compliance, vm(1), vm(2)
      close (20)
   end subroutine writeconvergence

end module fea
