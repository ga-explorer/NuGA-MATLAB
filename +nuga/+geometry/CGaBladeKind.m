classdef CGaBladeKind < int32
    %CGABLADEKIND Geometric kind of a CGA blade.
    %   UNDEFINED, DIRECTION (free blade at infinity), TANGENT (zero-radius round), FLAT
    %   (line, plane, ...) or ROUND (point pair, circle, sphere, ...). Port of
    %   nuga.geometry.enums.CGaBladeKind (same member names and values).
    enumeration
        UNDEFINED (0)
        DIRECTION (1)
        TANGENT   (2)
        FLAT      (3)
        ROUND     (4)
    end
end
