classdef ScalingRotor < nuga.algebra.Versor
    %SCALINGROTOR An even versor S acting by x -> S x ~S: a rotation times the scaling factor S ~S.
    %   s = nuga.algebra.ScalingRotor(multivector)
    %   s = nuga.algebra.ScalingRotor.fromVectorsPair(source, target) maps source to target.
    %   s.ScalingFactor is S ~S, and s.rotor() is the Rotor without the scaling.
    %
    %   See also nuga.algebra.Rotor, nuga.algebra.Versor.

    properties (Dependent)
        ScalingFactor       % S ~S (1 x N)
    end

    methods
        function obj = ScalingRotor(multivector)
            %SCALINGROTOR ScalingRotor(multivector).
            obj@nuga.algebra.Versor(multivector);
            obj.Right = multivector.reverse();
        end

        function s = get.ScalingFactor(obj), s = obj.Multivector.normSquared(); end

        function Y = apply(obj, X)
            %APPLY S X ~S.
            Y = obj.sandwich(X);
        end

        function s = inverse(obj)
            %INVERSE The scaling rotor of the inverse map.
            s = feval(class(obj), obj.Multivector.versorInverse());
        end

        function r = rotor(obj)
            %ROTOR The rotor without the scaling; an error unless S ~S is positive.
            f = obj.ScalingFactor;
            if ~all(f > 0.0)
                error('nuga:ValueError', 'S ~S is not positive.');
            end
            r = nuga.algebra.Rotor(obj.Multivector / sqrt(f));
        end

        function tf = isValid(obj, tolerance)
            %ISVALID True if S is an even versor.
            if nargin < 2, tolerance = 1e-10; end
            tf = obj.Multivector.isEven() && obj.Multivector.isVersor(tolerance);
        end
    end

    methods (Static)
        function s = identity(algebra)
            %IDENTITY The scaling rotor 1.
            s = nuga.algebra.ScalingRotor(nuga.algebra.GeometricAlgebra.fromSpace(algebra).scalar(1.0));
        end

        function s = fromVectorsPair(source, target, scalingFactor)
            %FROMVECTORSPAIR Takes the direction of source to that of target in their plane (Euclidean angles).
            %   The default scaling factor |target| / |source| maps source to target.
            if nargin < 3, scalingFactor = target.enorm() ./ source.enorm(); end
            if ~all(scalingFactor > 0.0)
                error('nuga:ValueError', 'The scaling factor of a rotor must be positive.');
            end
            r = nuga.algebra.Rotor.fromTwoVectors(source, target);
            s = nuga.algebra.ScalingRotor(r.Multivector * sqrt(scalingFactor));
        end
    end
end
