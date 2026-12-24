classdef FramePlane
    %FRAMEPLANE One plane of a frame bivector (port of the frozen dataclass in quadratic_bivector_suite.py).
    %   p = nuga.validations.FramePlane(a, b, w, s) is the plane spanned by the frame axes a and b
    %   (1-based; Python 0-based) with weight w and metric sign product s = J_a*J_b (+1 elliptic,
    %   -1 hyperbolic, 0 null). Immutable value object.

    properties (SetAccess = immutable)
        A   % first frame axis (1-based)
        B   % second frame axis (1-based)
        W   % plane weight
        S   % J_a * J_b
    end

    methods
        function obj = FramePlane(a, b, w, s)
            %FRAMEPLANE Plane of axes a, b (1-based), weight w and sign product s.
            obj.A = a;
            obj.B = b;
            obj.W = w;
            obj.S = s;
        end
    end
end
