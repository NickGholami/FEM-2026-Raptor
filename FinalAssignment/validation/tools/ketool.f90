program ketool
   !! Validation tool: prints the 8x8 element stiffness from plane42_ke.
   !! stdin: elform, E, nu, t, then x1 y1 ... x4 y4
   use types
   use fedata
   use plane42
   implicit none
   real(wp) :: xe(8), ke(8,8), E, nu, t
   integer :: i
   read (*, *) elform
   read (*, *) E, nu, t
   read (*, *) xe
   call plane42_ke(xe, E, nu, t, ke)
   do i = 1, 8
      write (*, '(8es24.15)') ke(i, :)
   end do
end program ketool
