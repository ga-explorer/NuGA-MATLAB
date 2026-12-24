classdef MemorylessPassivity
    %MEMORYLESSPASSIVITY A real 2 x 2 map split into R*I + S*J and a conjugate-linear part.
    %   m = nuga.symmetry.MemorylessPassivity(M) for a 2 x 2 matrix
    %   m = nuga.symmetry.MemorylessPassivity.fromDqGains(dGain, qGain) for diag([dGain, qGain])
    %
    %   The map is passive exactly when R >= ConjugateMagnitude. RhoJ, the conjugate-linear share of
    %   the map, is at most PASSIVE_RHO_BOUND = 1/sqrt(2) for a passive map.
    %
    %   See also nuga.symmetry.Passivity, nuga.symmetry.RotatingFrameOperator.

    properties (Constant)
        PASSIVE_RHO_BOUND = 1 / sqrt(2)     % largest RhoJ of a passive map
    end

    properties (SetAccess = private)
        R                       % coefficient of the identity
        S                       % coefficient of the quarter turn J
        ConjugateMagnitude      % size of the conjugate-linear part
    end

    properties (Dependent)
        IsPassive               % true if R >= ConjugateMagnitude
        RhoJ                    % conjugate-linear share of the map
    end

    methods
        function obj = MemorylessPassivity(M)
            %MEMORYLESSPASSIVITY MemorylessPassivity(M).
            if ~isequal(size(M), [2, 2])
                error('nuga:ValueError', 'A 2 x 2 map is required.');
            end
            obj.R = 0.5 * (M(1, 1) + M(2, 2));
            obj.S = 0.5 * (M(2, 1) - M(1, 2));
            obj.ConjugateMagnitude = 0.5 * hypot(M(1, 1) - M(2, 2), M(1, 2) + M(2, 1));
        end

        function tf = get.IsPassive(obj), tf = obj.R >= obj.ConjugateMagnitude - 1e-15; end

        function r = get.RhoJ(obj)
            d = norm([obj.R, obj.S, obj.ConjugateMagnitude]);
            r = obj.ConjugateMagnitude / (d + (d == 0));
        end
    end

    methods (Static)
        function m = fromDqGains(dGain, qGain)
            %FROMDQGAINS The split of diag([dGain, qGain]).
            m = nuga.symmetry.MemorylessPassivity(diag([dGain, qGain]));
        end
    end
end
