classdef CGaBladeEncoding < int32
    %CGABLADEENCODING How a CGA blade encodes its geometry.
    %   OPNS_OR_IPNS (either), VGA, HGA, PGA (embedded model blades), OPNS (outer product
    %   null space) or IPNS (inner product null space). Port of
    %   nuga.geometry.enums.CGaBladeEncoding (same member names and values).
    enumeration
        OPNS_OR_IPNS (0)
        VGA          (1)
        HGA          (2)
        PGA          (3)
        OPNS         (4)
        IPNS         (5)
    end
end
