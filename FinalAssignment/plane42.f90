module plane42

   !! This module contains subroutines specific to the plane42 element
   !!
   !! The plane42 element has 4 nodes. Each node has 2 degrees-of-freedom,
   !! namely, displacement along the \(x\)- and \(y\)-coordinate directions.
   !!
   !! The nodes are numbered counter-clockwise as indicated below. The
   !! figure also shows how the element edges are labelled. For example,
   !! edge 1 is the edge between element node 1 and 2.
   !!
   !!       N4    E3    N3
   !!          o------o
   !!          |      |
   !!       E4 |      | E2
   !!          |      |
   !!          o------o
   !!       N1    E1    N2
   !!
   !!
   !! `N1` = element node 1, `N2` = element node 2, etc
   !! `E1` = element face 1, `E2` = element face 2, etc

   use types
   use fedata, only: elform, pstrain   ! Step 0
   implicit none
   save

   private

   public :: plane42_ke, plane42_re, plane42_ss, plane42_ss_point, shape

contains

   subroutine plane42_ke(xe, young, nu, thk, ke)

      !! Step 0: element stiffness matrix. Only picks the routine for the
      !! element chosen on the ET line in the input file.

      real(wp), intent(in) :: young, nu, thk
      real(wp), dimension(:), intent(in) :: xe
      real(wp), dimension(:,:), intent(out) :: ke

      select case (elform)
       case ('Q4')
         call ke_q4(xe, young, nu, thk, ke)
       case ('Q6')
         ! Step 2: Q6 element, condensed to 8x8
         call ke_q6(xe, young, nu, thk, ke)
       case ('QM6')
         ! Step 4: QM6 = Q6 with G - Gbar (ke_q6 checks elform itself)
         call ke_q6(xe, young, nu, thk, ke)
       case default
         write (*, *) 'ERROR in plane42_ke: element ', trim(elform), ' is not implemented yet'
         stop
      end select
   end subroutine plane42_ke
!
!--------------------------------------------------------------------------------------------------
!
   subroutine ke_q4(xe, young, nu, thk, ke)

      !! Standard Q4 stiffness matrix with 2x2 Gauss integration.
      !! Step 0: this is the old plane42_ke, only renamed.

      real(wp), intent(in) :: young
      !! Young's Modulus for this element
      real(wp), intent(in) :: nu
      !! Poisson's Ratio for this element
      real(wp), intent(in) :: thk
      !! Thickness of this element
      real(wp), dimension(:), intent(in) :: xe
      !! Nodal coordinates of this element in undeformed configuration
      !!
      !! * `xe(1:2)` = \((x,y)\)-coordinates of element node 1
      !! * `xe(3:4)` = \((x,y)\)-coordinates of element node 1
      !! * `xe(5:6)` = \((x,y)\)-coordinates of element node 2
      !! * `xe(7:8)` = \((x,y)\)-coordinates of element node 2
      !!
      !! See also [[plane42]]
      real(wp), dimension(:,:), intent(out) :: ke
      !! Stiffness matrix


      real(wp) :: cmat(3,3)
      real(wp) :: n(2,8), bmat(3,8), jac(2,2), detjac, gp(2), w(2)
      integer :: i, j


      ! Step 0: C from build_cmat (plane stress or plane strain)
      call build_cmat(young, nu, cmat)

      ! >>>  2x2 Gauss integration (Eq. 8.13) replaces the analytical rectangle formula
      ! Gauss points and weights
      gp = [-1.0_wp, 1.0_wp] / sqrt(3.0_wp)
      w  = [ 1.0_wp, 1.0_wp]

      ke = 0
      do i = 1, 2
         do j = 1, 2
            call shape(xe, gp(i), gp(j), n, bmat, jac, detjac)
            ke(1:8,1:8) = ke(1:8,1:8) + w(i)*w(j) * matmul(transpose(bmat), matmul(cmat, bmat)) * detjac
         end do
      end do


      ke = ke*thk
   end subroutine ke_q4
!
!--------------------------------------------------------------------------------------------------
!
   subroutine ke_q6(xe, young, nu, thk, ke)

      !! Step 2: Q6 stiffness matrix (bullets 3 and 5).
      !! The Q4 displacements get 4 extra bump modes with heights a1..a4,
      !!    u = sum N_i u_i + (1-xi^2) a1 + (1-eta^2) a2
      !!    v = sum N_i v_i + (1-xi^2) a3 + (1-eta^2) a4
      !! so the strain is eps = B d + G a. This gives a 12x12 system
      !!    | k_rr  k_rc | | d |   | f |
      !!    | k_cr  k_cc | | a | = | 0 |
      !! The bumps are removed again by static condensation:
      !!    ke = k_rr - k_rc k_cc^-1 k_cr   (8x8, plugs into the normal assembly)

      ![image-comment](.image-comment/image-20261123-042500-ujzde8.png)

      real(wp), intent(in) :: young, nu, thk
      real(wp), dimension(:), intent(in) :: xe
      real(wp), dimension(:,:), intent(out) :: ke

      real(wp) :: cmat(3,3), n(2,8), bmat(3,8), jac(2,2), detjac, gam(2,2), gmat(3,4)
      real(wp) :: krr(8,8), krc(8,4), kcc(4,4), kccinv(4,4), gp(2), w(2), fac
      real(wp) :: gbar(3,4)   ! Step 4
      integer :: i, j

      call build_cmat(young, nu, cmat)

      gp = [-1.0_wp, 1.0_wp] / sqrt(3.0_wp)
      w  = [ 1.0_wp, 1.0_wp]

      ! Step 4: for QM6, the element average of G (zero for rectangles)
      gbar = 0
      ! gbar er nul som defualt, og hvis vi har elform == QM6 så returnerer gm6_gbar en "opdateret" gbar, som ikke længere er nul
      if (elform == 'QM6') call qm6_gbar(xe, gbar)

      ![image-comment](.image-comment/image-20261123-042600-gxd6nc.png)
      ! The three blocks, integrated with 2x2 Gauss points like Q4
      krr = 0
      krc = 0
      kcc = 0
      do i = 1, 2
         do j = 1, 2
            call shape(xe, gp(i), gp(j), n, bmat, jac, detjac, gam)
            call bump_gmat(gp(i), gp(j), gam, gmat)
            ![image-comment](.image-comment/image-20261126-044900-qm6kbl.png)
            ! Hvis vi bruger QM6 så er gbar ikke nul, hvis vi bruger Q4 eller Q6 så er gbar nul
            gmat = gmat - gbar   ! Step 4: QM6 uses G - Gbar (Gbar = 0 for Q6)
            fac = w(i)*w(j)*detjac*thk
            krr = krr + fac * matmul(transpose(bmat), matmul(cmat, bmat))   ! corners <-> corners (old Q4)
            krc = krc + fac * matmul(transpose(bmat), matmul(cmat, gmat))   ! bumps   -> corners
            kcc = kcc + fac * matmul(transpose(gmat), matmul(cmat, gmat))   ! bumps  <-> bumps
         end do
      end do

      ![image-comment](.image-comment/image-20261123-042700-f10epf.png)
      ! Static condensation (bullet 5): k_cr = k_rc^T
      call inv_small(kcc, kccinv, 4)
      ke(1:8,1:8) = krr - matmul(krc, matmul(kccinv, transpose(krc)))
   end subroutine ke_q6
!
!--------------------------------------------------------------------------------------------------
!
   subroutine bump_gmat(xi, eta, gam, gmat)

      !! Step 2: [G] = strains from the 4 bump modes at the point (xi, eta), eps_bump = G a.
      !! Same idea as [B], but for the bump shapes P1 = 1-xi^2 and P2 = 1-eta^2.
      !! Order of the bump heights: a = [a1 (u, P1), a2 (u, P2), a3 (v, P1), a4 (v, P2)]

      real(wp), intent(in) :: xi, eta, gam(2,2)
      real(wp), intent(out) :: gmat(3,4)
      real(wp) :: dp1(2), dp2(2)

      ![image-comment](.image-comment/image-20261123-042800-91dhod.png)
      ! Derivatives w.r.t. x and y: [d/dx; d/dy] = [Gamma] [d/dxi; d/deta]
      dp1 = matmul(gam, [ -2*xi, 0.0_wp ])     ! P1 = 1 - xi^2
      dp2 = matmul(gam, [ 0.0_wp, -2*eta ])    ! P2 = 1 - eta^2

      gmat = 0
      gmat(1,1) = dp1(1)       ! eps_x  = du/dx
      gmat(1,2) = dp2(1)
      gmat(2,3) = dp1(2)       ! eps_y  = dv/dy
      gmat(2,4) = dp2(2)
      gmat(3,1) = dp1(2)       ! gam_xy = du/dy + dv/dx
      gmat(3,2) = dp2(2)
      gmat(3,3) = dp1(1)
      gmat(3,4) = dp2(1)
   end subroutine bump_gmat
   !
   !--------------------------------------------------------------------------------------------------
   !
   subroutine qm6_gbar(xe, gbar)

      !! Step 4: QM6 (bullet 4). The average of G over the element,
      !!    Gbar = sum( G det J ) / sum( det J )   over the 2x2 Gauss points
      !! QM6 uses G - Gbar instead of G. Then G averages to zero over the
      !! element for any shape, so a uniform stress cannot push on the bumps
      !! and the element passes the patch test. For rectangles Gbar = 0.

      ![image-comment](.image-comment/image-20261126-044800-qm6gbr.png)

      real(wp), dimension(:), intent(in) :: xe
      real(wp), intent(out) :: gbar(3,4)

      real(wp) :: n(2,8), bmat(3,8), jac(2,2), detjac, gam(2,2), gmat(3,4), gp(2), area
      integer :: i, j

      gp = [-1.0_wp, 1.0_wp] / sqrt(3.0_wp)
      gbar = 0
      area = 0
      do i = 1, 2
         do j = 1, 2
            call shape(xe, gp(i), gp(j), n, bmat, jac, detjac, gam)
            call bump_gmat(gp(i), gp(j), gam, gmat)
            gbar = gbar + gmat * detjac   ! sum of G det J (all weights are 1)
            area = area + detjac          ! sum of det J = the element area
         end do
      end do
      gbar = gbar / area
   end subroutine qm6_gbar
!
!--------------------------------------------------------------------------------------------------
!
   subroutine inv_small(a, ainv, m)

      !! Step 2: vi bruger basicallly bare denne subrutine til at finde inverse af k_cr


      integer, intent(in) :: m
      real(wp), intent(in) :: a(m,m)
      real(wp), intent(out) :: ainv(m,m)
      real(wp) :: aug(m,2*m), row(2*m)
      integer :: i, k, p

      ![image-comment](.image-comment/image-20261123-042900-zdoc9i.png)
      aug = 0
      aug(:,1:m) = a
      do i = 1, m
         aug(i,m+i) = 1
      end do
      do k = 1, m
         p = k - 1 + maxloc(abs(aug(k:m,k)), 1)
         if (abs(aug(p,k)) < tiny(1.0_wp)) then
            print *, 'ERROR in plane42/inv_small: singular matrix'
            stop
         end if
         row = aug(k,:)
         aug(k,:) = aug(p,:)
         aug(p,:) = row
         aug(k,:) = aug(k,:) / aug(k,k)
         do i = 1, m
            if (i /= k) aug(i,:) = aug(i,:) - aug(i,k)*aug(k,:)
         end do
      end do
      ainv = aug(:,m+1:2*m)
   end subroutine inv_small
!
!--------------------------------------------------------------------------------------------------
!
   subroutine q6_bumps(xe, de, young, nu, a)
      ![image-comment](.image-comment/image-20261126-144803-e1thj6.png)
      ! For Q6 elementer regnede vi a, på måden vist på ovenstående billede. Men vi ka se at G indgår,så for QM6 vil vi istedet G bruger G-G_bar

      !! Step 3: recover the 4 bump heights of a Q6 element after the solve.
      !! The bumps were condensed away in ke_q6, so they are not in the solution D.
      !! From the 2nd row of the 12x12 system:
      !!    k_cr d + k_cc a = 0   ->   a = -k_cc^-1 k_cr d
      !! The thickness cancels out of a, so t = 1 is used here.

      ![image-comment](.image-comment/image-20261126-031500-rcv3ab.png)

      real(wp), intent(in) :: young, nu
      real(wp), dimension(:), intent(in) :: xe, de
      real(wp), intent(out) :: a(4)

      real(wp) :: cmat(3,3), n(2,8), bmat(3,8), jac(2,2), detjac, gam(2,2), gmat(3,4)
      real(wp) :: krc(8,4), kcc(4,4), kccinv(4,4), gp(2), fac
      real(wp) :: gbar(3,4)   ! Step 4
      integer :: i, j

      call build_cmat(young, nu, cmat)
      gp = [-1.0_wp, 1.0_wp] / sqrt(3.0_wp)

      ![image-comment](.image-comment/image-20261126-045000-qm6sig.png)
      ! Step 4: QM6 recovers its bumps with G - Gbar, like it was built in ke_q6
      gbar = 0
      if (elform == 'QM6') call qm6_gbar(xe, gbar)

      ! Same Gauss loop as in ke_q6, but only k_rc and k_cc are needed
      krc = 0
      kcc = 0
      do i = 1, 2
         do j = 1, 2
            call shape(xe, gp(i), gp(j), n, bmat, jac, detjac, gam)
            call bump_gmat(gp(i), gp(j), gam, gmat)
            ! For Q6 så er gbar = 0
            gmat = gmat - gbar   ! Step 4
            fac = detjac
            krc = krc + fac * matmul(transpose(bmat), matmul(cmat, gmat))
            kcc = kcc + fac * matmul(transpose(gmat), matmul(cmat, gmat))
         end do
      end do

      ! a = -k_cc^-1 k_cr d,  with k_cr = k_rc^T
      call inv_small(kcc, kccinv, 4)
      a = -matmul(kccinv, matmul(transpose(krc), de(1:8)))
   end subroutine q6_bumps
!
!--------------------------------------------------------------------------------------------------
!
   subroutine plane42_re(xe, eface, fe, thk, re)

      !! This subroutine computes the element load vector due
      !! to surface traction (traction is always perpendicular
      !! to element face).

      integer, intent(in) :: eface
      !! Element face where traction (pressure) is applied

      real(wp), intent(in) :: fe
      !! Value of surface traction (pressure)
      real(wp), intent(in) :: thk
      !! Thickness of this element
      real(wp), dimension(:), intent(in) :: xe
      !! Nodal coordinates of this element in undeformed configuration (see also [[plane42_ke]])
      real(wp), intent(out) :: re(8)
      !! Element force vector
      !!
      !! * `re(1:2)` = \((f_x^1, f_y^1)\) force at element node 1 in \(x\)- and y-direction
      !! * `re(3:4)` = \((f_x^2, f_y^2)\) force at element node 1 in \(x\)- and y-direction
      !! * etc...
      real(wp) :: aa, bb, nface(2,8), f(2)

      aa = (xe(3)-xe(1))/2
      bb = (xe(8)-xe(2))/2

      nface = 0
      f = 0
      if (eface == 1) then
         nface(1,1) = aa
         nface(1,3) = aa
         nface(2,2) = aa
         nface(2,4) = aa
         f = [0.0_wp, fe]
      elseif (eface == 2) then
         nface(1,3) = bb
         nface(1,5) = bb
         nface(2,4) = bb
         nface(2,6) = bb
         f = [-fe, 0.0_wp]
      elseif (eface == 3) then
         nface(1,5) = aa
         nface(1,7) = aa
         nface(2,6) = aa
         nface(2,8) = aa
         f = [0.0_wp, -fe]
      elseif (eface == 4) then
         nface(1,1) = bb
         nface(1,7) = bb
         nface(2,2) = bb
         nface(2,8) = bb
         f = [fe, 0.0_wp]
      endif
      re = matmul(transpose(nface), f) * thk
   end subroutine plane42_re







!
!--------------------------------------------------------------------------------------------------
!
   subroutine plane42_ss(xe, de, young, nu, estress, estrain)

      !! This subrotuine computes the element stress and strain (The location inside the element
      !! where stress and and strain is evaluated, is defined inside the subroutine).

      real(wp), intent(in) :: young
      !! Young's Modulus for this element
      real(wp), intent(in) :: nu
      !! Poisson's Ratio for this element
      real(wp), dimension(:), intent(in)  :: xe
      !! Nodal coordinates of this element in undeformed configuration (see also [[plane42_ke]])
      real(wp), dimension(:), intent(in)  :: de
      !! Displacement field
      !!
      !! * `de(1:2)` = displacement of element node 1 along \(x\)- and \(y\)-axis, respectively
      !! * `de(3:4)` = displacement of element node 2 along \(x\)- and \(y\)-axis, respectively
      !! * etc...
      real(wp), dimension(:), intent(out) :: estress
      !! Stress at a point inside the element
      !!
      !! * `estress(1)` = \(\sigma_{11}\)
      !! * `estress(2)` = \(\sigma_{22}\)
      !! * `estress(3)` = \(\sigma_{12}\)
      real(wp), dimension(:), intent(out) :: estrain
      !! Strain at a point inside the element
      !!
      !! * `estrain(1)` = \(\epsilon_{11}\)
      !! * `estrain(2)` = \(\epsilon_{22}\)
      !! * `estrain(3)` = \(\epsilon_{12}\)

      real(wp) :: bmat(3, 8), cmat(3, 3)
      real(wp) :: n(2,8), jac(2,2), detjac
      real(wp) :: gam(2,2), gmat(3,4), a(4)   ! Step 3
      real(wp) :: gbar(3,4)   ! Step 4

      ! Build strain-displacement matrix at the centroid (xi = eta = 0)
      call shape(xe, 0.0_wp, 0.0_wp, n, bmat, jac, detjac, gam)


      ! Compute element strain
      estrain = matmul(bmat, de)

      ![image-comment](.image-comment/image-20261126-031600-sig3cd.png)
      ! Step 3: for Q6 the bumps also strain the material, eps = B d + G a
      if (elform == 'Q6' .or. elform == 'QM6') then   ! Step 4: also QM6
         ! g6_bumps returnerer a
         call q6_bumps(xe, de, young, nu, a)
         ! bump_gmat returnerer G matricen
         call bump_gmat(0.0_wp, 0.0_wp, gam, gmat)
         ![image-comment](.image-comment/image-20261126-045000-qm6sig.png)
         gbar = 0                                      ! Step 4: QM6 uses G - Gbar
         if (elform == 'QM6') call qm6_gbar(xe, gbar)  ! Step 4
         gmat = gmat - gbar                            ! Step 4
         estrain = estrain + matmul(gmat, a)
      end if

      ! Step 0: C from build_cmat (plane stress or plane strain)
      call build_cmat(young, nu, cmat)

      ! Compute element stress
      estress = matmul(cmat, estrain)

      !   ! Build strain-displacement matrix
      !   bmat = 0

      !   ! Compute element strain
      !   estrain = matmul(bmat, de)

      !   ! Build constitutive matrix (plane stress)
      !   cmat = 0

      !   ! Compute element stress
      !   estress = matmul(cmat, estrain)

      !   ! Compute principal stress and direction
      !   print *, 'WARNING in plane42/plane42_ss: subroutine incomplete -- you need to' &
      !      // 'add some code in this subroutine'
   end subroutine plane42_ss


   !
!--------------------------------------------------------------------------------------------------
!
   subroutine plane42_ss_point(xe, de, young, nu, xi, eta, estress)

      !! This subroutine computes the element stress in the point (xi, eta),
      !! given in natural coordinates (-1 to 1). The centroid is (0, 0) and
      !! the upper-left corner (node 4) is (-1, 1).

      real(wp), intent(in) :: young, nu, xi, eta
      real(wp), dimension(:), intent(in)  :: xe, de
      real(wp), dimension(:), intent(out) :: estress

      real(wp) :: bmat(3, 8), cmat(3, 3)
      real(wp) :: n(2,8), jac(2,2), detjac
      real(wp) :: gam(2,2), gmat(3,4), a(4), eps(3)   ! Step 3
      real(wp) :: gbar(3,4)   ! Step 4

      ! Strain-displacement matrix
      call shape(xe, xi, eta, n, bmat, jac, detjac, gam)


      ! Step 0: C from build_cmat (plane stress or plane strain)
      call build_cmat(young, nu, cmat)

      ![image-comment](.image-comment/image-20261126-031600-sig3cd.png)
      ! Step 3: strain from the corners, plus the bumps for Q6 (eps = B d + G a)
      eps = matmul(bmat, de)
      if (elform == 'Q6' .or. elform == 'QM6') then   ! Step 4: also QM6
         call q6_bumps(xe, de, young, nu, a)
         call bump_gmat(xi, eta, gam, gmat)
         ![image-comment](.image-comment/image-20261126-045000-qm6sig.png)
         gbar = 0                                      ! Step 4: QM6 uses G - Gbar
         if (elform == 'QM6') call qm6_gbar(xe, gbar)  ! Step 4
         gmat = gmat - gbar                            ! Step 4
         eps = eps + matmul(gmat, a)
      end if

      estress = matmul(cmat, eps)
   end subroutine plane42_ss_point


   !
!--------------------------------------------------------------------------------------------------
!

   subroutine shape(xe, xi, eta, n, bmat, jac, detjac, gam_out)


      !! Shape function matrix [N], strain-displacement matrix [B], Jacobian matrix [J]
      !! and its determinant |[J]| in the point (xi, eta) (Notes, Eqs. 8.1-8.9)

      real(wp), dimension(:), intent(in) :: xe
      !! Nodal coordinates of this element in undeformed configuration (see also [[plane42_ke]])
      real(wp), intent(in) :: xi, eta
      !! Natural coordinates of the point
      real(wp), intent(out) :: n(2,8), bmat(3,8), jac(2,2), detjac
      real(wp), intent(out), optional :: gam_out(2,2)
      !! Step 2: optional output of [Gamma] = [J]^-1 (needed for the Q6 bump strains)

      real(wp) :: nv(4), dndxi(4), dndeta(4), gam(2,2)
      real(wp) :: lmat(3,4), gamt(4,4), ntilde(4,8)
      integer :: i


      ![image-comment](.image-comment/image-20261028-180408-m278lu.png)

      ! Shape functions and their derivatives w.r.t. xi and eta (Eq. 8.1)
      nv     = [ (1-xi)*(1-eta), (1+xi)*(1-eta), (1+xi)*(1+eta), (1-xi)*(1+eta) ] / 4
      dndxi  = [ -(1-eta),  (1-eta), (1+eta), -(1+eta) ] / 4
      dndeta = [ -(1-xi),  -(1+xi),  (1+xi),   (1-xi)  ] / 4

      ! Shape function matrix [N]
      n = 0
      do i = 1, 4
         n(1, 2*i-1) = nv(i)
         n(2, 2*i)   = nv(i)
      end do

      ![image-comment](.image-comment/image-20261028-180603-jlj467.png)
      ![image-comment](.image-comment/image-20261028-180514-c4blya.png)



      ! Jacobian matrix (Eq. 8.4): J11 = dx/dxi, J12 = dy/dxi, J21 = dx/deta, J22 = dy/deta
      jac(1,1) = sum(dndxi  * xe(1:7:2))
      jac(1,2) = sum(dndxi  * xe(2:8:2))
      jac(2,1) = sum(dndeta * xe(1:7:2))
      jac(2,2) = sum(dndeta * xe(2:8:2))
      detjac = jac(1,1)*jac(2,2) - jac(1,2)*jac(2,1)

      if (detjac <= 0) then
         print *, 'ERROR in plane42/shape: |J| <= 0 (element nodes not counter-clockwise?)'
         stop
      end if

      ![image-comment](.image-comment/image-20261028-180842-86a51j.png)

      ! Inverted Jacobian [Gamma] (Eq. 8.5)
      gam(1,:) = [  jac(2,2), -jac(1,2) ] / detjac
      gam(2,:) = [ -jac(2,1),  jac(1,1) ] / detjac
      if (present(gam_out)) gam_out = gam   ! Step 2

      ! [L] (Eq. 8.6)
      lmat = 0
      lmat(1,1) = 1
      lmat(2,4) = 1
      lmat(3,2) = 1
      lmat(3,3) = 1

      ! [Gamma~] (Eq. 8.7)
      gamt = 0
      gamt(1:2,1:2) = gam
      gamt(3:4,3:4) = gam

      ! [N~] (Eq. 8.8)
      ntilde = 0
      do i = 1, 4
         ntilde(1, 2*i-1) = dndxi(i)
         ntilde(2, 2*i-1) = dndeta(i)
         ntilde(3, 2*i)   = dndxi(i)
         ntilde(4, 2*i)   = dndeta(i)
      end do

      ! [B] = [L][Gamma~][N~] (Eq. 8.9)
      bmat = matmul(lmat, matmul(gamt, ntilde))
   end subroutine shape
!
!--------------------------------------------------------------------------------------------------
!
   subroutine build_cmat(young, nu, cmat)

      !! Step 0: constitutive matrix C, plane stress (default) or plane strain (if pstrain).
      !! Replaces the 3 identical copies of the C lines in plane42_ke, plane42_ss and plane42_ss_point.

      real(wp), intent(in) :: young, nu
      real(wp), intent(out) :: cmat(3,3)
      real(wp) :: fact

      cmat = 0
      if (pstrain) then
         ! plane strain
         fact = young/((1+nu)*(1-2*nu))
         cmat(1,1) = fact*(1-nu)
         cmat(1,2) = fact*nu
         cmat(2,1) = fact*nu
         cmat(2,2) = fact*(1-nu)
         cmat(3,3) = fact*(1-2*nu)/2
      else
         ! plane stress (same as before)
         fact = young/(1-nu**2)
         cmat(1,1) = fact
         cmat(1,2) = fact*nu
         cmat(2,1) = fact*nu
         cmat(2,2) = fact
         cmat(3,3) = fact*(1-nu)/2
      end if
   end subroutine build_cmat

end module plane42
